"""
Distributed dataloaders for pretraining.

BOS-aligned bestfit:
   - Every row starts with BOS token
   - Documents packed using best-fit algorithm to minimize cropping
   - When no document fits remaining space, crops a document to fill exactly
   - 100% utilization (no padding), ~35% tokens cropped at T=2048

Compared to the original tokenizing_distributed_data_loader:
BOS-aligned loses ~35% of tokens to cropping, but ensures that
there are fewer "confusing" tokens in the train/val batches as every token can
now attend back to the BOS token and sees the full context of the document.

Fallback to the original if you have very limited data AND long documents:
https://github.com/karpathy/nanochat/blob/3c3a3d7/nanochat/dataloader.py#L78-L117
"""

import torch
import pyarrow.parquet as pq

from nanochat.common import get_dist_info
from nanochat.dataset import list_parquet_files

def _document_batches(split, resume_state_dict, tokenizer_batch_size):
    """
    Infinite iterator over document batches (list of text strings) from parquet files.

    Handles DDP sharding and approximate resume. Each yield is (text_batch, (pq_idx, rg_idx, epoch))
    where text_batch is a list of document strings, indices track position for resumption,
    and epoch counts how many times we've cycled through the dataset (starts at 1).
    """
    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()

    parquet_paths = list_parquet_files()
    assert len(parquet_paths) != 0, "No dataset parquet files found, did you run dataset.py?"
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]

    resume_pq_idx = resume_state_dict["pq_idx"] if resume_state_dict is not None else 0
    resume_rg_idx = resume_state_dict["rg_idx"] if resume_state_dict is not None else None
    resume_epoch = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1
    first_pass = True
    pq_idx = resume_pq_idx
    epoch = resume_epoch

    while True:  # iterate infinitely (multi-epoch)
        pq_idx = resume_pq_idx if first_pass else 0
        while pq_idx < len(parquet_paths):
            filepath = parquet_paths[pq_idx]
            pf = pq.ParquetFile(filepath)
            # Start from resume point if resuming on same file, otherwise from DDP rank
            if first_pass and (resume_rg_idx is not None) and (pq_idx == resume_pq_idx):
                base_idx = resume_rg_idx // ddp_world_size
                base_idx += 1  # advance by 1 so we don't repeat data after resuming
                rg_idx = base_idx * ddp_world_size + ddp_rank
                if rg_idx >= pf.num_row_groups:
                    pq_idx += 1
                    continue
                resume_rg_idx = None  # only do this once
            else:
                rg_idx = ddp_rank
            while rg_idx < pf.num_row_groups:
                rg = pf.read_row_group(rg_idx)
                batch = rg.column('text').to_pylist()
                for i in range(0, len(batch), tokenizer_batch_size):
                    yield batch[i:i+tokenizer_batch_size], (pq_idx, rg_idx, epoch)
                rg_idx += ddp_world_size
            pq_idx += 1
        first_pass = False
        epoch += 1


def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split,
    tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None,
    buffer_size=1000
):
    """
    BOS-aligned dataloader with Best-Fit Cropping.

    Reduces token waste compared to simple greedy cropping by searching a buffer
    for documents that fit well, while maintaining 100% utilization (no padding).

    Algorithm for each row:
    1. From buffered docs, pick the LARGEST doc that fits entirely
    2. Repeat until no doc fits
    3. When nothing fits, crop a doc to fill remaining space exactly

    Key properties:
    - Every row starts with BOS
    - 100% utilization (no padding, every token is trained on)
    - Approximately 35% of all tokens are discarded due to cropping  TODO! 35% in default max_seq_len=2048, dive into the detail shape of data may make it better?
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"

    row_capacity = T + 1
    batches = _document_batches(split, resume_state_dict, tokenizer_batch_size)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    pq_idx, rg_idx, epoch = 0, 0, 1

    def refill_buffer():
        nonlocal pq_idx, rg_idx, epoch
        doc_batch, (pq_idx, rg_idx, epoch) = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token, num_threads=tokenizer_threads)
        for tokens in token_lists:
            doc_buffer.append(tokens)

    # Pre-allocate buffers once: layout is [inputs (B*T) | targets (B*T)]
    # This gives us contiguous views and a single HtoD transfer
    use_cuda = device == "cuda"
    row_buffer = torch.empty((B, row_capacity), dtype=torch.long) # for building rows without creating Python lists
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda) # staging area (CPU)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device) # on-device buffer
    cpu_inputs = cpu_buffer[:B * T].view(B, T) # a few views into these buffers just for convenience
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    while True:
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                # Ensure buffer has documents
                while len(doc_buffer) < buffer_size:
                    refill_buffer()

                remaining = row_capacity - pos

                # Find largest doc that fits entirely
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len

                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    doc_len = len(doc)
                    row_buffer[row_idx, pos:pos + doc_len] = torch.tensor(doc, dtype=torch.long)
                    pos += doc_len
                else:
                    # No doc fits - crop shortest in buffer to fill remaining and minimize waste
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos:pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining

        # Copy to pinned CPU buffer, then single HtoD transfer
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])

        state_dict = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}

        # Single HtoD copy into persistent GPU buffer and yield
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        yield inputs, targets, state_dict

def tokenizing_distributed_data_loader_bos_bestfit(*args, **kwargs):
    """Helper that omits state_dict from yields."""
    for inputs, targets, state_dict in tokenizing_distributed_data_loader_with_state_bos_bestfit(*args, **kwargs):
        yield inputs, targets

if __name__ == "__main__":
    import time
    from nanochat.tokenizer import get_tokenizer

    t0_total = time.perf_counter()

    tokenizer = get_tokenizer()
    row_capacity = 2048 + 1
    split = "train"
    resume_state_dict = None
    tokenizer_batch_size = 128
    batches = _document_batches(split, resume_state_dict, tokenizer_batch_size)
    bos_token = tokenizer.get_bos_token_id()

    doc_buffer = []
    buffer_size = 1000
    tokenizer_threads = 4

    total_docs = 0
    total_tokens_seen = 0
    cropped_docs = 0
    cropped_tokens = 0
    total_rows = 0

    # timing stats
    refill_calls = 0
    refill_time = 0.0
    packing_time = 0.0

    # 用可变状态，别再让 pq_idx/epoch 在函数里变成局部幽灵
    state = {
        "pq_idx": 0,
        "rg_idx": 0,
        "epoch": 1,
        "done": False,
    }

    max_parquet = 370   # 统计前 5 个 parquet: pq_idx = 0,1,2,3,4

    def refill_buffer():
        nonlocal_refill_start = time.perf_counter()

        if state["done"]:
            return

        doc_batch, (pq_idx, rg_idx, epoch) = next(batches)

        # 一旦读到第 5 号 parquet（即 pq_idx == 5），直接停
        if pq_idx >= max_parquet:
            state["done"] = True
            return

        state["pq_idx"] = pq_idx
        state["rg_idx"] = rg_idx
        state["epoch"] = epoch

        token_lists = tokenizer.encode(
            doc_batch,
            prepend=bos_token,
            num_threads=tokenizer_threads
        )
        for tokens in token_lists:
            doc_buffer.append(tokens)

        return time.perf_counter() - nonlocal_refill_start

    while not state["done"] or len(doc_buffer) > 0:
        row_start = time.perf_counter()
        pos = 0

        while pos < row_capacity:
            while len(doc_buffer) < buffer_size and not state["done"]:
                dt = refill_buffer()
                if dt is not None:
                    refill_calls += 1
                    refill_time += dt

            # 没新数据且 buffer 也空了，就彻底结束
            if len(doc_buffer) == 0:
                break

            remaining = row_capacity - pos

            best_idx = -1
            best_len = 0
            for i, doc in enumerate(doc_buffer):
                doc_len = len(doc)
                if doc_len <= remaining and doc_len > best_len:
                    best_idx = i
                    best_len = doc_len

            if best_idx >= 0:
                doc = doc_buffer.pop(best_idx)
                doc_len = len(doc)
                pos += doc_len
                total_tokens_seen += doc_len
                total_docs += 1
            else:
                shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                doc = doc_buffer.pop(shortest_idx)

                pos += remaining
                cropped_tokens += len(doc) - remaining
                total_tokens_seen += len(doc)
                cropped_docs += 1
                total_docs += 1

        # 这一 row 至少装过一点东西，才算一行
        if pos > 0:
            total_rows += 1

        packing_time += time.perf_counter() - row_start

        # 当前 row 连一份都填不满，而且也不会再有新数据了
        if state["done"] and len(doc_buffer) == 0:
            break

    total_time = time.perf_counter() - t0_total

    print(f"stopped at pq_idx: {state['pq_idx']}")
    print(f"total_rows: {total_rows}")
    print(f"total_docs: {total_docs}")
    print(f"cropped docs: {cropped_docs}/{total_docs} = {cropped_docs/total_docs:.2%}")
    print(f"cropped tokens: {cropped_tokens}/{total_tokens_seen} = {cropped_tokens/total_tokens_seen:.2%}")
    print()
    print(f"refill calls: {refill_calls}")
    print(f"refill time: {refill_time:.4f}s")
    print(f"packing time: {packing_time:.4f}s")
    print(f"total time: {total_time:.4f}s")
    if total_rows > 0:
        print(f"time per row: {total_time / total_rows:.6f}s")
    if total_docs > 0:
        print(f"time per doc: {total_time / total_docs:.6f}s")

    """
    last result:
    stopped at pq_idx: 49
    total_rows: 960904
    total_docs: 2671616
    cropped docs: 911794/2671616 = 34.13%
    cropped tokens: 770776670/2739668966 = 28.13%

    refill calls: 20872
    refill time: 597.6213s
    packing time: 1033.8337s
    total time: 1034.0556s
    time per row: 0.001076s
    time per doc: 0.000387s
    """