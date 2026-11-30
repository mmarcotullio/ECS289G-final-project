The professor asks us to maintain a list of AI prompts used for this project

Required acknowledgment format (at time of submission):

“I acknowledge the use of [insert AI system(s) and link] to [specific use of GenAI]. The prompts used include [list of prompts]. The output from these prompts was used to [explain the use].”

# List of AI tools used, and prompts:
1. Gemini 3.1 Pro: 
    1. "Given our project scope: [description of our project research question, and datasets used], provide the necessary skeleton files, including a README.md, and config.yaml. No executable code, just filenames and comments." 
2. Claude (https://claude.com/claude-code)
    1. "Implement src/models.py and src/train.py per our plan written in PLAN.md. Load the pretrained Prithvi-EO-2.0-300M-TL backbone via TerraTorch with the six HLS bands and four seasonal timestamps."
    2. "Look at the SpatialAggregationDecoder I've written, and ensure that there are no errors. It should properly map Prithvi's 14×14 patch grid to the 14×14 MODIS albedo grid, with frozen, LoRA and full fine-tuning modes sharing the same head. Then attach it to the backbone."
     3. "Inspect the skeleton code I've written in src/dataset.py and fill in gaps. It should load each chip's "6x4x224x224 HLS, normalize with the published band statistics (PRITHVI_V2_MEAN and PRITHVI_V2_STD), and returns the 14×14 MODIS albedo target with its MCD43A2 quality mask and the time/location coordinates Prithvi expects. Also add the per-cell feature extractor (band means/stds, NDVI, SAVI, EVI, lat/lon) for the random forest baseline"
     4. "In train.py, write a quality-masked Huber training loop with separate backbone/decoder learning rates."
     5. "Update configs/config.yaml, requirements.txt, and README.md."
     6. "Build the data pipeline to pull HLS v2 surface reflectance (Landsat and Sentinel-2, six bands, 30 m), ESA WorldCover 2021 land cover, and MODIS MCD43A3 black-sky albedo for the Mojave box, 2022–2023, using Microsoft Planetary Computer STAC for HLS and WorldCover, and a NASA Earthdata login in ~/.netrc for MCD43A3"
     7. (Claude, Cowork) "this is list of things that has been done and thing that are pending and need to be done [...] the project is there in my downloads please check" — used to write src/train_rf.py (B1 random forest + reference baselines), implement src/evaluate.py and src/interpret.py from their outlines, test them on synthetic chips, and draft a short literature review with citations for the report.
     8. "use [list of checkpoints] to build a figure with the following: [description of results, description of style]"

3. Claude Code (Claude Opus 5.5, https://claude.com/claude-code)
    1. "Walk me through the files and give me an overview of the codebase." — used to understand the codebase.
    2. "I want to see if the fine-tuned head is actually learning something. Make some plotting code so we can show the per-chip comparisons, per-chip offsets and cell errors." — Claude proposed the LoRA-update comparison, and wrote src/figures.py and the analysis.
    3. "Add levers to the code so we can prototype the fine-tuned head: a higher learning rate, different edge padding, block-averaged reflectances, a deeper convolutional head, and a UNet decoder, since papers suggest it performs well for this kind of task." — Claude wrote the training flags in src/train.py, and checked output shapes and gradients.
    4. "Run a few seeds of the deeper head, tuning the UNet learning rate, and make these into an ensemble." — scripts/run_head_experiments.sh and src/ensemble.py (test-time augmentation and ensembles).
    5. "Monitor the training runs and let me know if there are any causes for alarm in the output."
    6. "Check the code for legibility and add comments to the new functions." — final cleanup of the code above.
    7. "Combine the results in to a single .md for easy comparison"
    8. "Write a script to create a figure which compares gain vs NDVI patchiness, and write a script for a figure which shows the improvement in the fine-tuned head on brightness." — Claude wrote src/cell_features.py, scripts/fig_gain_vs_patchiness.py and scripts/fig_tuned_gain_vs_brightness.py.
