# Example config template (adapt to each repository's native format)

dataset = "{{DATASET_NAME}}"
dataset_root = "{{DATASET_PATH}}"
model_name = "{{MODEL_NAME}}"

train_cfg = {
    "epochs": {{HP_EPOCHS}},
    "epoch_size": {{HP_EPOCH_SIZE}},
    "batch_size": {{HP_BATCH_SIZE}},
    "lr": {{HP_LR}},
    "seed": {{HP_SEED}}
}
