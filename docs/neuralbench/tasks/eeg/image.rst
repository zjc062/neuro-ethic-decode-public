Image decoding
==============

| **Name**: image
| **Category**: cognitive decoding
| **Dataset**: :py:class:`~neuralset.studies.Gifford2022Large` (THINGS-EEG2)
| **Objective**: :bdg-dark:`Retrieval`
| **Split**: Predefined

Usage
~~~~~

.. code-block:: bash

   neuralbench eeg image

.. dropdown:: Show ``config.yaml``

   .. literalinclude:: ../../../../neuralbench-repo/neuralbench/tasks/eeg/image/config.yaml
      :language: yaml


Score saved THINGS-EEG2 predictions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use one pair of score archives from the THINGS-EEG2 retrieval experiment per
participant, model, control condition and repetition count. Each split uses its
own 200-image gallery. From the checkout root, use Python with NumPy to
evaluate aligned four-repeat predictions.

.. code-block:: bash

   python neuralbench-repo/neuralbench/experiments/image_core/scoring.py \
       --calibration scores/calibration_R4_aligned.npz --test scores/test_R4_aligned.npz

With NeuralBench installed, ``python -m neuralbench.experiments.image_core.scoring`` accepts the same arguments.

When starting from ``neuralbench eeg image`` predictions, build the two score
archives separately. Supply held-out calibration and test splits, with the
gallery order and foil choices fixed for each. Each archive contains three
aligned arrays.

* ``full_scores`` has shape ``(n_queries, 200)`` and contains finite cosine
  scores. Compute it as ``query_embeddings @ gallery_embeddings.T`` with
  unit-normalized rows in both matrices.
* ``target`` and ``omitted_foil`` are integer vectors of length ``n_queries``.
  Each row specifies two distinct zero-based gallery columns. Removing the foil
  gives the target-present menu. Removing the target gives the target-absent menu.

Save each split with ``np.savez(path, full_scores=scores, target=target, omitted_foil=foil)``.

The JSON report gives top-1 and top-5 retrieval over all 200 images, assigning
tied targets their worst tied rank. For the two 199-image menus, the threshold
is the 95th percentile of target-absent calibration maxima (NumPy's ``higher``
method). The test accepts a query when its menu maximum exceeds that threshold.
An accepted target-present prediction is correct only if the target wins uniquely.

To reproduce the original ``conditions`` report, run the scorer once per
participant and model. For example, put all 12 score archives for participant
1's ridge model in one directory and run this command from the checkout root.

.. code-block:: bash

   python neuralbench-repo/neuralbench/experiments/image_core/scoring.py --scores-dir scores/sub-01/ridge

The filenames follow ``{calibration,test}_R{1,4}_{aligned,pairing_control,no_eeg_prior}.npz``.
Each archive supplies the scores for its condition. The pairing control assigns
another image's EEG prediction within the same session grouping. The no-EEG
prior uses the normalized mean of the fit trials' image embeddings for every
query. Within each split and repetition count, keep the gallery order and each
row's target and omitted foil identical across all three conditions.

For each repetition count and condition, ``test`` uses that condition's own
calibration threshold. ``test_at_aligned_threshold`` scores the same test
queries at the aligned calibration threshold for that repetition count.

Description
~~~~~~~~~~~

The image decoding task involves decoding visual stimuli from EEG recordings [Benchetrit2023]_. In this task, we use the Gifford2022Large dataset [Gifford2022Large]_, which contains EEG data recorded while subjects viewed images from the THINGS database, a large-scale collection of naturalistic object images [Hebart2019]_. The goal is to retrieve the presented image based on the EEG signals and a fixed pretrained image feature extractor.

Dataset Notes
~~~~~~~~~~~~~

* We use [Gifford2022Large]_ for evaluation because test images were recorded in separate runs, limiting the potential impact of temporal correlations on decoding performance.

Additional Datasets
~~~~~~~~~~~~~~~~~~~

The following additional EEG image-decoding datasets can also be used with this task:

* ``Xu2024Alljoined`` (Alljoined1) -- 8 participants, 64-channel EEG at 512 Hz, viewing static images from the Natural Scenes Dataset (NSD) [Xu2024Alljoined]_.
* ``Xu2025Alljoined`` (Alljoined-1.6M) -- 20 participants viewing static images in EEG [Xu2025Alljoined]_. Source: `NEMAR <https://doi.org/10.82901/nemar.nm000134>`_.
* ``Grootswagers2022Human`` (THINGS-EEG1) -- 50 participants, 64-channel EEG at 1000 Hz, viewing rapid serial visual presentation (RSVP) streams covering all 1,854 THINGS object concepts; uses the dataset's predefined train/test split [Grootswagers2022]_.

To run with an alternate dataset:

.. code-block:: bash

   neuralbench eeg image --dataset xu2024alljoined

References
~~~~~~~~~~

.. [Benchetrit2023] Benchetrit, Yohann, Hubert Banville, and Jean-Rémi King. "Brain decoding: toward real-time reconstruction of visual perception." arXiv preprint arXiv:2310.19812 (2023).
.. [Gifford2022Large] Gifford, Alessandro T., et al. "A large and rich EEG dataset for modeling human visual object recognition." NeuroImage 264 (2022): 119754.
.. [Hebart2019] Hebart, Martin N., et al. "THINGS: A database of 1,854 object concepts and more than 26,000 naturalistic object images." PloS one 14.10 (2019): e0223792.
.. [Xu2024Alljoined] Xu, Jonathan, et al. "Alljoined -- A dataset for EEG-to-Image decoding." arXiv preprint arXiv:2404.05553 (2024).
.. [Xu2025Alljoined] Xu, Jonathan, et al. "Alljoined-1.6M: A Million-Trial EEG-Image Dataset for Evaluating Affordable Brain-Computer Interfaces." arXiv preprint arXiv:2508.18571 (2025).
.. [Grootswagers2022] Grootswagers, Tijl, et al. "Human EEG recordings for 1,854 concepts presented in rapid serial visual presentation streams." Scientific Data 9.1 (2022): 3.
