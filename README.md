# Temporal Policy

Provides implementation for Temporal Policy. See the associated [Project Page](https://dmiller12.github.io/TemporalPolicyWebpage/)

![Temporal Policy Overview](media/overview.png)

## Installation
```bash
uv sync
```

To install the dependencies for the robomimic env use
```bash
uv sync --extra robomimic
```
## Reproducing Simulation Results 
### Download Training Data
Under the repo root, create data subdirectory:
```console
mkdir data
```
Run the following to download the data and process it.
```bash
./get_data_and_process.sh
```
Note that the full dataset is quite large (256GB).
For single tasks you can extract individual parts from the script, ex:
```bash
BASE_DATASET_DIR="data/robomimic"
echo "Using base dataset directory: $BASE_DATASET_DIR"

# lift - ph

python -m robomimic.scripts.download_datasets --tasks lift --dataset_types ph --hdf5_types raw --download_dir $BASE_DATASET_DIR 

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/lift/ph/demo_v15.hdf5 \
--output_name low_dim_v15.hdf5

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/lift/ph/low_dim_v15.hdf5 --output $BASE_DATASET_DIR/lift/ph/low_dim_abs_v15.hdf5

rm $BASE_DATASET_DIR/lift/ph/low_dim_v15.hdf5

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/lift/ph/demo_v15.hdf5 \
--output_name image_v15.hdf5 --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84

python -m  temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/lift/ph/image_v15.hdf5 --output $BASE_DATASET_DIR/lift/ph/image_abs_v15.hdf5

rm $BASE_DATASET_DIR/lift/ph/demo_v15.hdf5
rm $BASE_DATASET_DIR/lift/ph/image_v15.hdf5
```

### Running for a single seed
```console
wandb login
```

Launch training with seed 42
```console
python train.py --config-dir=. --config-name=train_temporal_policy_unet_image_workspace.yaml training.seed=42 training.device=cuda:0 hydra.run.dir='data/outputs/${now:%Y.%m.%d}/${now:%H.%M.%S}_${name}_${task_name}'
```

This will create a directory in format `data/outputs/yyyy.mm.dd/hh.mm.ss_<method_name>_<task_name>` where configs, logs and checkpoints are written to. The policy will be evaluated every 50 epochs with the success rate logged as `test/mean_score` on wandb, as well as videos for some rollouts.

Configs are provided for temporal policy, diffusion policy, and conditional flow matching 

### Evaluate Pre-trained Checkpoints

Run the evaluation script:
```console
python eval.py --checkpoint data/0550-test_mean_score=0.969.ckpt --output_dir data/eval_output --device cuda:0
```

## License
This repository is released under the MIT license. See [LICENSE](LICENSE) for additional details.

## Acknowledgement
* Codebase is derived from [Diffusion Policy](https://github.com/real-stanford/diffusion_policy).

## Citation

```bibtex
@misc{miller2026temporalpolicyhistoryinitializedaction,
      title={Temporal Policy: History-Initialized Action Generation for Robotic Learning from Demonstration}, 
      author={Dylan Miller and Martin Jagersand},
      year={2026},
      eprint={2607.29482},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2607.29482}, 
}
```
