Typing decoding
===============

| **Name**: typing
| **Category**: cognitive decoding
| **Dataset**: :py:class:`~neuralset.studies.Levy2026NoninvasiveEeg`
| **Objective** :bdg-info:`Multiclass classification`
| **Split**: Leave-sentences-out

Usage
~~~~~

.. code-block:: bash

   neuralbench eeg typing

.. dropdown:: Show ``config.yaml``

   .. literalinclude:: ../../../../neuralbench-repo/neuralbench/tasks/eeg/typing/config.yaml
      :language: yaml


Description
~~~~~~~~~~~

This task predicts which key a participant pressed from EEG recorded while they typed sentences shown on a screen [Levy2026eeg]_. It uses the EEG recordings from the SpanishBCBL dataset [Levy2026NoninvasiveEeg]_.

Dataset Notes
~~~~~~~~~~~~~

* The task configuration uses ``SimilaritySplit`` to keep similar sentences in the same partition.

References
~~~~~~~~~~

.. [Levy2026eeg] Lévy, Jarod, et al. "Noninvasive decoding of typed sentences from human brain activity." Nature Neuroscience (2026).
.. [Levy2026NoninvasiveEeg] Pinet, Svetlana, et al. `DECOMEG -- Brain Activity During Typing (MEG & EEG) (SpanishBCBL) <https://huggingface.co/datasets/bcbl190626/SpanishBCBL>`_. Hugging Face (2025).
