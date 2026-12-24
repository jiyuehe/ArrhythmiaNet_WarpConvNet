# Copyright 2026 Jiyue He
# Contact: jiyuehe@alumni.upenn.edu
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#%%
import os
from pathlib import Path

import numpy as np
import torch

# WarpConvNet reads LOG_LEVEL when its loggers are created during import.
os.environ.setdefault('LOG_LEVEL', 'ERROR')

import modules
from modules.unet_warpconvnet import WarpUNet

script_dir = Path(__file__).resolve().parent


def create_model(parameters, rhythm):
   # Focal activation time or flutter phase (sin, cos) and tissue mask.
   channels = {0: 1, 1: 3}[rhythm]
   return WarpUNet(parameters['n_timepoints'], channels).to(parameters['device'])


#%%
# settings
train_predict_flag = 0 # 1: train; 0: predict
testing_data_flag = 0 # 0: simulation data; 1: clinical data
arrhythmia_flag = 0 # 0: focal; 1: flutter
continue_training_flag = 1 # 0: train from scratch; 1: load best_unet_model.pth and continue training

parameters = {}
parameters['batch_size'] = 3 # number of training samples. 1 sample is an electrograms-activation_maps pairs of 1 simulation on 1 geometry
parameters['n_variants'] = 10  # Electrode distributions per simulation for training and validation.
parameters['checkpoint_candidates'] = 3  # Keep the epochs with the lowest validation losses.
parameters['final_validation_passes'] = 4  # Each pass adds n_variants fresh masks per simulation.
parameters['simulation_cache_gib'] = 64  # RAM limit for training and validation samples. Set to 0 to disable.
parameters['learning_rate'] = 1e-4 # too small or too big are both bad
parameters['epochs'] = 60 # maximum training epochs. may stop earlier with early stopping
parameters['early_stopping_patience'] = 15 # stop training if no improvement for this many epochs
if arrhythmia_flag == 0:
   parameters['data_folder_simulation'] = Path('/home/j/Desktop/hdd/share_folder/simulation_results/one_focal')
   parameters['result_folder'] = script_dir / 'result' / 'focal'
   parameters['t_start'] = 0
   parameters['time_step'] = 1
   parameters['n_timepoints'] = 500
   parameters['t_end'] = parameters['t_start'] + parameters['n_timepoints'] * parameters['time_step']
if arrhythmia_flag == 1:
   parameters['data_folder_simulation'] = Path('/home/j/Desktop/hdd/share_folder/simulation_results/flutter')
   parameters['result_folder'] = script_dir / 'result' / 'flutter'
   parameters['t_start'] = 500
   parameters['time_step'] = 1
   parameters['n_timepoints'] = 500
   parameters['t_end'] = parameters['t_start'] + parameters['n_timepoints'] * parameters['time_step']
parameters['data_folder_mesh'] = Path('/home/j/Desktop/ssd/carto3_data/processed')
parameters['data_folder_patient'] = Path('/home/j/Documents/box/carto3_files/data_npz/good')
processed_clinical = script_dir / 'result' / 'processed_clinical_data'
if not processed_clinical.is_dir():
   processed_clinical = Path('/home/j/Desktop/ssd/git/ArrhythmiaNet/result/processed_clinical_data')
parameters['data_folder_processed_clinical'] = processed_clinical

if not torch.cuda.is_available():
   raise RuntimeError('WarpConvNet requires CUDA. Select the CUDA-enabled Python interpreter in .vscode/settings.json.')
parameters['device'] = torch.device('cuda')
modules.utility.ensure_result_folder(parameters['result_folder'])

#%%
model_path = parameters['result_folder'] / 'best_unet_model.pth'
resume = continue_training_flag == 1 and model_path.is_file()
if train_predict_flag == 1 or testing_data_flag == 0:
   file_names_train, file_names_validation, file_names_test = modules.utility.categorize_files_into_train_validation_test(
      parameters['data_folder_simulation'], parameters['result_folder'],
      new_split=train_predict_flag == 1 and not resume,
   )
   parameters['file_names_train'] = file_names_train
   parameters['file_names_validation'] = file_names_validation
   parameters['file_names_test'] = file_names_test
   split_summary = f'n_train: {len(file_names_train)}, n_validation: {len(file_names_validation)}, n_test: {len(file_names_test)}'

#%%
if train_predict_flag == 1:
   print(split_summary)
   parameters['model'] = create_model(parameters, arrhythmia_flag)
   print(f'WarpUNet created with {sum(p.numel() for p in parameters["model"].parameters())} parameters')
   if resume:
      parameters['model'].load_checkpoint(model_path)
      print(f'loaded pre-trained model from {model_path}')
   elif continue_training_flag == 1:
      print(f'pre-trained model not found at {model_path}; training from scratch')

   # train the model
   modules.train_predict.train_model(parameters, arrhythmia_flag, train_predict_flag)

   # plot loss history
   modules.result_analysis.plot_loss_history(parameters['result_folder'])
   print('done')

# predict using the trained model
if train_predict_flag == 0:
   prediction_header = ['model prediction']

   if testing_data_flag == 0: # simulation
      prediction_header.insert(0, split_summary)
      N = 10 # a number, or len(file_names_test)
      file_names_test = np.array(parameters['file_names_test'])
      if N < len(file_names_test):
         indices = np.linspace(0, len(file_names_test) - 1, N, dtype=int) # uniformly sample N files
         file_names_test = file_names_test[indices]
      prediction_groups = [('predict simulation', arrhythmia_flag, file_names_test)]
   elif testing_data_flag == 1: # clinical
      # file_names_test_sinus_rhythm = []
      file_names_test_sinus_rhythm = [
         '60_2-LA_ACTIVATION',
         '89_1-LAFAM SNS',
         '91_2-LA sinus voltage baseline',
         '91_2-LA sinus with ablation lesions',
         '92_1-la volt',
         '94_1-1-ReLA voltage_sinus',
         '95_1-SINUS CARTO FINDER', 
         '99_2-LaFAM_cartofinder_data',
         '100_1-LA FAM1',
         '101_1-lagood',
      ]

      # file_names_test_focal = []
      file_names_test_focal = [
         '10_2-LA FAM',
         '16_2-LA FAM',
         '49_2-1-ReLA',
         '49_2-LA',
         '83_2-1-ReLA',
         '111_6-LA', 
         '112_6-LA CL 300',
      ]

      file_names_test_flutter = [
         '19_1-x',
         '23_4-1-la voltage',
         '23_4-Map',
         '26_2-1-la2',
         '26_2-la',
         '81_1-LA_d',
         '102_2-1-1-ReLA FAM AT',
         '102_2-LA FAM AFL1edit',
         '104_2-LA fam',
         '105_3-LA FAM',
         '107_3-LA CL 270',
         '109_3-LA FAM',
         '110_1-LA FAM',
         '113_6-1-Rp-LA_CL 230_EDIT',
         '113_6-LA_CL 230',
         '113_6-LA_CL 230_EDIT',
         '114_1-LA fam afl 250',
         '114_1-LA fam afl 250_pre abl',
      ]

      prediction_groups = [
         (label, flag, [name + '_clinical_data.npz' for name in names])
         for label, flag, names in (
            ('predict clinical sinus rhythm', 0, file_names_test_sinus_rhythm),
            ('predict clinical focal', 0, file_names_test_focal),
            ('predict clinical flutter', 1, file_names_test_flutter),
         )
      ]

      segment_counts = []
      electrode_counts = []
      voxel_counts = []
      for _, _, group_file_names in prediction_groups:
         for file_name in group_file_names:
            name_prefix = file_name[:-len('_clinical_data.npz')]
            catheter_path = parameters['data_folder_patient'] / f'{name_prefix}_carto_catheter_processed.npz'
            with np.load(catheter_path, allow_pickle=False) as catheter_data:
               n_segments = catheter_data['electrode_positions'].shape[0]
            clinical_path = parameters['data_folder_processed_clinical'] / file_name
            with np.load(clinical_path, allow_pickle=False) as clinical_data:
               activation_times = clinical_data['activation_times']
            mesh_path = parameters['data_folder_mesh'] / f'{name_prefix}_mesh.npz'
            with np.load(mesh_path, allow_pickle=False) as mesh_data:
               n_voxels = mesh_data['voxel'].shape[0]
            n_electrodes = np.count_nonzero(np.isfinite(activation_times) & (activation_times != 0))
            segment_counts.append(n_segments)
            electrode_counts.append(n_electrodes)
            voxel_counts.append(n_voxels)

      for label, counts in (('Catheter recording segments', segment_counts),
                            ('Good electrodes', electrode_counts),
                            ('1 mm voxels', voxel_counts)):
         prediction_header.append(f'{label} (all rhythms): {np.mean(counts):.1f} +/- {np.std(counts):.1f} (n={len(counts)}), range {np.min(counts)}-{np.max(counts)}')

   print(*prediction_header, sep='\n')
   for group_label, prediction_arrhythmia_flag, group_file_names in prediction_groups:
      if len(group_file_names) == 0:
         continue
      rhythm_folder = 'focal' if prediction_arrhythmia_flag == 0 else 'flutter'
      model_folder = script_dir / 'result' / rhythm_folder
      parameters['result_folder'] = model_folder / group_label
      modules.utility.ensure_result_folder(parameters['result_folder'])

      with modules.utility.prediction_log(parameters['result_folder'], prediction_header):
         print(f'Prediction and analysis: {group_label} (n={len(group_file_names)})')
         parameters['model'] = create_model(parameters, prediction_arrhythmia_flag)
         parameters['model'].load_checkpoint(model_folder / 'best_unet_model.pth')

         predicted_data, truth_data, electrode_masks = modules.train_predict.predict(
            parameters, group_file_names, testing_data_flag, prediction_arrhythmia_flag, train_predict_flag
         )

         # convert all elements to numpy arrays if they are tensors
         predicted_data = [x.numpy() if hasattr(x, 'numpy') else x for x in predicted_data]
         truth_data = [x.numpy() if hasattr(x, 'numpy') else x for x in truth_data]

         print('prediction done')

         # Compare maps, including the full ground truth for simulations.
         modules.result_analysis.plot_truth_and_predicted_map(
            truth_data, predicted_data, group_file_names, parameters, testing_data_flag, prediction_arrhythmia_flag, electrode_masks
         )
         print('done')

#%%
