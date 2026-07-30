#!/bin/bash

# This script holds the commands that were used to go from raw robosuite demo.hdf5 files
# to our processed low-dim and image hdf5 files.

BASE_DATASET_DIR="data/robomimic"
echo "Using base dataset directory: $BASE_DATASET_DIR"



### NOTE: we use done-mode 2 for PH / MH (dones on task success and end of trajectory) ###


### ph ###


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

# can - ph
#
python -m robomimic.scripts.download_datasets --tasks can --dataset_types ph --hdf5_types raw --download_dir $BASE_DATASET_DIR 

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/can/ph/demo_v15.hdf5 \
--output_name low_dim_v15.hdf5

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/can/ph/low_dim_v15.hdf5 --output $BASE_DATASET_DIR/can/ph/low_dim_abs_v15.hdf5

rm $BASE_DATASET_DIR/can/ph/low_dim_v15.hdf5

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/can/ph/demo_v15.hdf5 \
--output_name image_v15.hdf5 --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/can/ph/image_v15.hdf5 --output $BASE_DATASET_DIR/can/ph/image_abs_v15.hdf5

rm $BASE_DATASET_DIR/can/ph/demo_v15.hdf5
rm $BASE_DATASET_DIR/can/ph/image_v15.hdf5

# square - ph

python -m robomimic.scripts.download_datasets --tasks square --dataset_types ph --hdf5_types raw --download_dir $BASE_DATASET_DIR 

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/square/ph/demo_v15.hdf5 \
--output_name low_dim_v15.hdf5

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/square/ph/low_dim_v15.hdf5 --output $BASE_DATASET_DIR/square/ph/low_dim_abs_v15.hdf5

rm $BASE_DATASET_DIR/square/ph/low_dim_v15.hdf5

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/square/ph/demo_v15.hdf5 \
--output_name image_v15.hdf5 --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/square/ph/image_v15.hdf5 --output $BASE_DATASET_DIR/square/ph/image_abs_v15.hdf5

rm $BASE_DATASET_DIR/square/ph/demo_v15.hdf5
rm $BASE_DATASET_DIR/square/ph/image_v15.hdf5

# transport - ph

python -m robomimic.scripts.download_datasets --tasks transport --dataset_types ph --hdf5_type raw --download_dir $BASE_DATASET_DIR 

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/transport/ph/demo_v15.hdf5 \
--output_name low_dim_v15.hdf5

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/transport/ph/low_dim_v15.hdf5 --output $BASE_DATASET_DIR/transport/ph/low_dim_abs_v15.hdf5

rm $BASE_DATASET_DIR/transport/ph/low_dim_v15.hdf5

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/transport/ph/demo_v15.hdf5 \
--output_name image_v15.hdf5 --camera_names shouldercamera0 shouldercamera1 robot0_eye_in_hand robot1_eye_in_hand --camera_height 84 --camera_width 84

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/transport/ph/image_v15.hdf5 --output $BASE_DATASET_DIR/transport/ph/image_abs_v15.hdf5

rm $BASE_DATASET_DIR/transport/ph/demo_v15.hdf5
rm $BASE_DATASET_DIR/transport/ph/image_v15.hdf5

# tool hang - ph

python -m robomimic.scripts.download_datasets --tasks tool_hang --dataset_types ph --hdf5_types raw --download_dir $BASE_DATASET_DIR 

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/tool_hang/ph/demo_v15.hdf5 \
--output_name low_dim_v15.hdf5

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/tool_hang/ph/low_dim_v15.hdf5 --output $BASE_DATASET_DIR/tool_hang/ph/low_dim_abs_v15.hdf5

rm $BASE_DATASET_DIR/tool_hang/ph/low_dim_v15.hdf5

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/tool_hang/ph/demo_v15.hdf5 \
--output_name image_v15.hdf5 --camera_names sideview robot0_eye_in_hand --camera_height 240 --camera_width 240

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/tool_hang/ph/image_v15.hdf5 --output $BASE_DATASET_DIR/tool_hang/ph/image_abs_v15.hdf5

rm $BASE_DATASET_DIR/tool_hang/ph/demo_v15.hdf5
rm $BASE_DATASET_DIR/tool_hang/ph/image_v15.hdf5


### mh ###


# lift - mh

python -m robomimic.scripts.download_datasets --tasks lift --dataset_types mh --hdf5_types raw --download_dir $BASE_DATASET_DIR 

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/lift/mh/demo_v15.hdf5 \
--output_name low_dim_v15.hdf5

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/lift/mh/low_dim_v15.hdf5 --output $BASE_DATASET_DIR/lift/mh/low_dim_abs_v15.hdf5

rm $BASE_DATASET_DIR/lift/mh/low_dim_v15.hdf5

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/lift/mh/demo_v15.hdf5 \
--output_name image_v15.hdf5 --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/lift/mh/image_v15.hdf5 --output $BASE_DATASET_DIR/lift/mh/image_abs_v15.hdf5

rm $BASE_DATASET_DIR/lift/mh/demo_v15.hdf5
rm $BASE_DATASET_DIR/lift/mh/image_v15.hdf5

# can - mh

python -m robomimic.scripts.download_datasets --tasks can --dataset_types mh --hdf5_types raw --download_dir $BASE_DATASET_DIR 

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/can/mh/demo_v15.hdf5 \
--output_name low_dim_v15.hdf5

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/can/mh/low_dim_v15.hdf5 --output $BASE_DATASET_DIR/can/mh/low_dim_abs_v15.hdf5

rm $BASE_DATASET_DIR/can/mh/low_dim_v15.hdf5

python -m  robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/can/mh/demo_v15.hdf5 \
--output_name image_v15.hdf5 --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/can/mh/image_v15.hdf5 --output $BASE_DATASET_DIR/can/mh/image_abs_v15.hdf5

rm $BASE_DATASET_DIR/can/mh/demo_v15.hdf5
rm $BASE_DATASET_DIR/can/mh/image_v15.hdf5

# square - mh

python -m robomimic.scripts.download_datasets --tasks square --dataset_types mh --hdf5_types raw --download_dir $BASE_DATASET_DIR 

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/square/mh/demo_v15.hdf5 \
--output_name low_dim_v15.hdf5

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/square/mh/low_dim_v15.hdf5 --output $BASE_DATASET_DIR/square/mh/low_dim_abs_v15.hdf5

rm $BASE_DATASET_DIR/square/mh/low_dim_v15.hdf5

python -m  robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/square/mh/demo_v15.hdf5 \
--output_name image_v15.hdf5 --camera_names agentview robot0_eye_in_hand --camera_height 84 --camera_width 84

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/square/mh/image_v15.hdf5 --output $BASE_DATASET_DIR/square/mh/image_abs_v15.hdf5

rm $BASE_DATASET_DIR/square/mh/demo_v15.hdf5
rm $BASE_DATASET_DIR/square/mh/image_v15.hdf5

# transport - mh

python -m robomimic.scripts.download_datasets --tasks transport --dataset_types mh --hdf5_types raw --download_dir $BASE_DATASET_DIR 

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/transport/mh/demo_v15.hdf5 \
--output_name low_dim_v15.hdf5

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/transport/mh/low_dim_v15.hdf5 --output $BASE_DATASET_DIR/transport/mh/low_dim_abs_v15.hdf5

rm $BASE_DATASET_DIR/transport/mh/low_dim_v15.hdf5

python -m robomimic.scripts.dataset_states_to_obs --done_mode 2 \
--dataset $BASE_DATASET_DIR/transport/mh/demo_v15.hdf5 \
--output_name image_v15.hdf5 --camera_names shouldercamera0 shouldercamera1 robot0_eye_in_hand robot1_eye_in_hand --camera_height 84 --camera_width 84

python -m temporal_policy.scripts.robomimic_dataset_conversion --input $BASE_DATASET_DIR/transport/mh/image_v15.hdf5 --output $BASE_DATASET_DIR/transport/mh/image_abs_v15.hdf5

rm $BASE_DATASET_DIR/transport/mh/demo_v15.hdf5
rm $BASE_DATASET_DIR/transport/mh/image_v15.hdf5


