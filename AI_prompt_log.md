The professor asks us to maintain a list of AI prompts used for this project

Required acknowledgment format (at time of submission):

“I acknowledge the use of [insert AI system(s) and link] to [specific use of GenAI]. The prompts used include [list of prompts]. The output from these prompts was used to [explain the use].”

# List of AI tools used, and prompts:
1. Gemini 3.1 Pro: 
    1. "Given our project scope: [description of our project research question, and datasets used], provide the necessary skeleton files, including a README.md, and config.yaml. No executable code, just filenames and comments." 
2. Claude
    1. "Implement src/models.py and src/train.py per our plan written in PLAN.md. Load the pretrained Prithvi-EO-2.0-300M-TL backbone via TerraTorch with the six HLS bands and four seasonal timestamps."
    2. "Look at the SpatialAggregationDecoder I've written, and ensure that there are no errors. It should properly map Prithvi's 14×14 patch grid to the 14×14 MODIS albedo grid, with frozen, LoRA and full fine-tuning modes sharing the same head. Then attach it to the backbone."
     3. "Inspect the skeleton code I've written in src/dataset.py and fill in gaps. It should load each chip's "6x4x224x224 HLS, normalize with the published band statistics (PRITHVI_V2_MEAN and PRITHVI_V2_STD), and returns the 14×14 MODIS albedo target with its MCD43A2 quality mask and the time/location coordinates Prithvi expects. Also add the per-cell feature extractor (band means/stds, NDVI, SAVI, EVI, lat/lon) for the random forest baseline"
     4. "In train.py, write a quality-masked Huber training loop with separate backbone/decoder learning rates."
     5. "Update configs/config.yaml, requirements.txt, and README.md."
     6. (Claude, Cowork) "this is list of things that has been done and thing that are pending and need to be done [...] the project is there in my downloads please check" — used to write src/train_rf.py (B1 random forest + reference baselines), implement src/evaluate.py and src/interpret.py from their outlines, test them on synthetic chips, and draft a short literature review with citations for the report.
