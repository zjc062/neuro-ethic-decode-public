# Kunz inner speech

Run the catalog from the repository root in the main NeuralBench environment.

Participant T12 provides a single-session CPU run from raw intracortical recordings through held-out word and behavior predictions. The workflow uses the public `interleavedVerbalBehaviors.zip` archive (777,419,058 bytes). The `download` stage reuses a complete archive at the configured path or fetches it from Dryad. If the API returns HTTP 401, set `DRYAD_API_TOKEN` in your environment or obtain the archive from the release page. To use a copy already on disk, pass `--set archive=path/to/interleavedVerbalBehaviors.zip`. To populate the default data directory from that copy, use `--set source=path/to/interleavedVerbalBehaviors.zip`. [Kunz data release](https://doi.org/10.5061/dryad.gf1vhhn1j)

From the repository root, run all three stages for T12. Replace `--execute` with `--json` to preview the participant, input file and output directory.

```bash
python main.py --experiment kunz/recording_window \
  --set 'participants=[T12]' \
  --set output=results/ieeg/inner_speech_access/T12 \
  --execute
```

To stop after acquisition, add `--stage download`. Run `--stage setup` with the same overrides to prepare features, then `--stage train test analysis` to fit and infer from them.

After acquisition, `setup` reads the T12 MATLAB recording and prepares three 280 × 128 trial-by-channel matrices using the first 100, 200 and 500 ms after the go cue. The joint `train+test+analysis` stage fits a scaler and a diagonal LDA classifier on each training fold and applies them to the held-out trials. All three windows use the same ten stratified folds and seed 33. The recording-window settings list the windows and identify the reference duration used for comparisons. For the separate `kunz/instruction_transfer` workflow, the instruction-transfer settings specify the post-cue duration and maximum fold count. [Recording-window settings](recording_window.json) · [Instruction-transfer settings](instruction_transfer.json)

Under `results/ieeg/inner_speech_access/T12/`, `participant_trials.json` lists each trial's cue label, timing and fold assignment. `prepared/T12.npz` holds the inputs, `T12_predictions.npz` holds the trial indices, fold IDs, labels and three prediction vectors, and `summary.json` reports the accuracies and selected participants. To reproduce the four-participant configuration (T12, T15, T16 and T17), run `python main.py --experiment kunz/recording_window --execute`. Its default results directory is `results/ieeg/inner_speech_access/`.
