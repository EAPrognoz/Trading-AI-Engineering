# GRU Code Lab: run the streaming memory example

This practice lab accompanies [Streaming GRU vs Dense in PyTorch](https://www.youtube.com/watch?v=iNlmR7jbWcc). It uses synthetic inputs to check what a fixed-size GRU state carries forward after an event has left the most recent 32 or 64 steps. No broker, quotes, or trained checkpoints are required.

[Download the practice ZIP](GRU_CODE_LAB_PRACTICE_PUBLIC_v1.zip) · [SHA-256](SHA256SUMS)

## Run the lab

Use Python with CPU PyTorch. The examples were verified with Python 3.12 and PyTorch 2.8.0+cpu. From the extracted folder, run:

```bash
python gru_memory_lab.py --receipt TORCH_SMOKE_RECEIPT.json
python stream_recovery.py
python read_archived.py
```

- **Memory:** One-bar updates and full-prefix replay agree at all 128 steps and in the final state (`atol=rtol=1e-12`). The carried states are approximately +0.15165533 and −0.15165533; resetting on just the last 32 or 64 steps gives zero. The hand-set weights demonstrate the mechanism, not forecast accuracy or learned noise filtering. The gate order is PyTorch's reset, update, candidate. In this controlled example the recurrent candidate affine term is zero.
- **Recovery:** The exercise rejects incomplete, duplicate, or out-of-order rows. The demonstrated gap policy resets state. A separate past-only replay can rebuild the state; never invent missing bars. The first eligible update after reset is update 64 in this example.
- **Archived EURUSD H1 results:** The reader displays saved historical validation aggregates for the population variance of the next eight observed log returns. The archive covers 678 accuracy origins, 454 steady-state eligible origins, 256 timed origins, and three seeds. It does not rerun the forecast benchmark, remeasure its latency, or demonstrate trading returns. Raw quotes, trained checkpoints, and scaler are not included.

The toy input and state are both shaped `[1, 1, 1]` but use different axes. The archived one-layer GRU used a `[1, 1, 21]` input, a `[1, 1, 16]` state, and a separate linear 16-to-1 output head. In a real stream, tie state to the stream, checkpoint, normalizer, feature cache, and last completed timestamp.
