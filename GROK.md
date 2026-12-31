# Independent audit request

Audit this commit of rbajaj5/QuadriFy-Pure-RoPE. State the commit hash you actually inspected. Separate executed checks from code review. Do not infer correctness from this README.

1. Diff the data generation, model, masking, initialization, optimizer and selection logic against [QuadriFy v1](https://github.com/rbajaj5/QuadriFy/blob/34aab81f58f8ee73108733de3d08679552e79236/v1.ipynb). Trace RoPE in both layers and prove or refute the absence of learned absolute positions. Compare the RNG state to the archive's separate rope_only harness as well.
2. Independently reconstruct the splits and check that target closings are shifted by one and receive only causal context. Check whether the earliest strict validation maximum is fixed once validation is perfect. Distinguish this checkpoint from the epoch-20 model.
3. Recompute the three seed scores for each method, all-ten rates and position profiles from the unsigned-byte files. Reload the numeric checkpoints, compare all 180,000 selected predictions and, if compute permits, retrain using the pinned versions. Report every difference.
4. Recompute first-five agreement with openings 1–5 and 6–10. Exclude equal-type pairs, examine other offsets, and propose a falsification test on new depths. Evaluate whether the observed agreement establishes an attention mechanism.
5. Separate new scores from archived results. Challenge any causal claim about removing the position table or a general conclusion about positional encodings. Treat seeds as the units of replication.

6. Compare ALiBi and pure RoPE at 125 and 2,500 updates. Identify which metrics can be checked from raw decisions and which require retraining. Verify that every pure RoPE seed drops at epoch 20.

Return a verdict for each claim with paths, commands, concrete counterexamples, severity and the narrowest defensible conclusion. Mark tests you could not execute.
