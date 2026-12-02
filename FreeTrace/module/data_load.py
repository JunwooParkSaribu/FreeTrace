import glob
import sys
import pandas as pd
import numpy as np
import os
from FreeTrace.module.trajectory_object import TrajectoryObj


def read_h5(file):
    with pd.HDFStore(file) as hdf_store:
        metadata = hdf_store.get_storer('data').attrs.metadata
        df_read = hdf_store.get('data')
    df_read = df_read.dropna()
    convert_dict = {'state': int, 'frame': int, 'traj_idx': int}
    df_read = df_read.astype(convert_dict)
    df_read = df_read.rename(columns={"alpha": "H"})
    return df_read, metadata


def read_csv(traj_file, diffusion_file):
    col_names = ['frame', 'x', 'y', 'z', 'state', 'K', 'H']
    csv_data = pd.read_csv(traj_file)
    if os.path.exists(diffusion_file):
        diff_data = pd.read_csv(diffusion_file)
        Hs = []
        Ks = []
        for traj_idx in csv_data['traj_idx'].unique():
            popp = diff_data[diff_data['traj_idx']==traj_idx]
            traj_len = len(csv_data[csv_data['traj_idx'] == traj_idx])
            Hs.extend([float(popp['H'].iloc[0])] * traj_len)
            Ks.extend([float(popp['K'].iloc[0])] * traj_len)
        K = np.array(Ks)
        H = np.array(Hs)
    else:
        K = np.zeros(len(csv_data.iloc[:, 1]))
        H = np.zeros(len(csv_data.iloc[:, 1]))
    z = np.zeros(len(csv_data.iloc[:, 1]))
    state = np.zeros(len(csv_data.iloc[:, 1]), dtype=np.int32)
    csv_data = csv_data.assign(z = z)
    csv_data = csv_data.assign(state = state)
    csv_data = csv_data.assign(K = K)
    csv_data = csv_data.assign(H = H)
    convert_dict = {'state': int, 'frame': int}
    csv_data = csv_data.astype(convert_dict)
    return csv_data


def read_diffusion_csv(file):
    csv_data = pd.read_csv(file)
    convert_dict = {'traj_idx': int, 'H': float, 'K': float}
    csv_data = csv_data.astype(convert_dict)
    return csv_data


def read_multiple_h5s(path:str):
    dfs = []
    meta_info = []
    files_not_same_conditions = []
    prefix = f'_biadd'

    if path.split('.')[-1] == 'h5':
        f_list = [path]
    else:
        f_list = glob.glob(f'{path}/*{prefix}.h5')
    for f_idx, file in enumerate(f_list):
        try:
            df, meta = read_h5(file)
            if f_idx == 0:
                meta_info.append(meta['sample_id'])

            if meta['sample_id'] not in meta_info:
                files_not_same_conditions.append(file)

            pure_f_name = file.split('/')[-1].split(f'{prefix}.h5')[0]
            df['filename'] = [pure_f_name] * len(df['traj_idx'])
            traj_indices = df['traj_idx']
            traj_indices = [f'{pure_f_name}_{idx}' for idx in traj_indices]
            df['traj_idx'] = traj_indices
            dfs.append(df)
        except:
            print(f'*** No trajectory data is found in the file: {file}, skipping this file. ***')

    grouped_df = pd.concat(dfs)

    if len(files_not_same_conditions) > 1:
        print('********************************************************************************************************************************************************')
        print("Below files were processed in different folders or seperately while the prediction with BI-ADD even though they are grouped for a same condition in the analysis.")
        print("Next time, it would be recommended to run BI-ADD with placing these files under a single folder to avoid unexpcted errors/bias if they have same condition.")
        for ff in files_not_same_conditions:
            print(ff)
        print('********************************************************************************************************************************************************')
    return grouped_df


def read_multiple_csv(path):
    dfs = []
    f_list = glob.glob(f'{path}/*_traces.csv')

    for f_idx, file in enumerate(f_list):
        diffusion_file = path+"/"+file.split("/")[-1].split("_traces")[0]+"_diffusion.csv"
        df = read_csv(file, diffusion_file)
        if 'traj_idx' in df:
            if f_idx != 0:
                pure_f_name = file.split('/')[-1].split(f'.csv')[0]
                df['filename'] = [pure_f_name] * len(df['traj_idx'])
                traj_indices = df['traj_idx']
                traj_indices = [f'{pure_f_name}_{idx}' for idx in traj_indices]
                df['traj_idx'] = traj_indices
            else:
                pure_f_name = file.split('/')[-1].split(f'.csv')[0]
                df['filename'] = [pure_f_name] * len(df['traj_idx'])
                traj_indices = df['traj_idx']
                traj_indices = [f'{pure_f_name}_{idx}' for idx in traj_indices]
                df['traj_idx'] = traj_indices
            dfs.append(df)
        else:
            print(f'** Couldn\'t find \'traj_idx\' column in the {file} -> skipped. **')
    print('')
    grouped_df = pd.concat(dfs) 
    return grouped_df


def read_multiple_diffusion_csv(path, traj_csv=None, cutoff=None):
    dfs = []
    f_list = glob.glob(f'{path}/*_diffusion.csv')
    for f_idx, file in enumerate(f_list):
        df = read_diffusion_csv(file)
        if 'traj_idx' in df:
            if f_idx != 0:
                pure_f_name = file.split('/')[-1].split(f'_diffusion.csv')[0]
                pure_f_name += f'_traces'
                df['filename'] = [pure_f_name] * len(df['traj_idx'])
                traj_indices = df['traj_idx']
                traj_indices = [f'{pure_f_name}_{idx}' for idx in traj_indices]
                df['traj_idx'] = traj_indices
            else:
                pure_f_name = file.split('/')[-1].split(f'_diffusion.csv')[0]
                pure_f_name += f'_traces'
                df['filename'] = [pure_f_name] * len(df['traj_idx'])
                traj_indices = df['traj_idx']
                traj_indices = [f'{pure_f_name}_{idx}' for idx in traj_indices]
                df['traj_idx'] = traj_indices
            dfs.append(df)
        else:
            print(f'** Couldn\'t find \'traj_idx\' column in the {file} -> skipped. **')
    print('')
    grouped_df = pd.concat(dfs)
    if cutoff is None and traj_csv is None:
        return grouped_df
    
    filetered_df = pd.DataFrame({})
    for single_traj_idx in traj_csv['traj_idx'].unique():
        if cutoff[0] <= len(traj_csv[traj_csv['traj_idx'] == single_traj_idx]) <= cutoff[1]:
            filetered_df = pd.concat((grouped_df[grouped_df['traj_idx']==single_traj_idx], filetered_df))
    return filetered_df


def read_localization(input_file:str|tuple, video=None):
    locals = {}
    locals_info = {}
    if type(input_file) is tuple:
        df = pd.read_csv(input_file[0], float_precision='round_trip')  # Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
        pixel_microns = input_file[1]
    else:
        df = pd.read_csv(input_file, float_precision='round_trip')  # Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
        pixel_microns = 1.0

    df = df.rename(columns={key:key.lower() for key in df.keys()})
    key_list = list(df.keys())
    assert 'frame' in key_list and 'x' in key_list and 'y' in key_list, f'The {input_file} must contains the columns frame, x and y at least.'

    try:
        for idx, row in df.iterrows():
            frame = int(row['frame'])
            # x, y, z: a file without a z column (a two-dimensional localization) is read with z = 0
            pos = [row['x']/pixel_microns, row['y']/pixel_microns, row['z']/pixel_microns if 'z' in df else 0.0]
            if frame not in locals:
                locals[frame] = []
                locals_info[frame] = []
            locals[frame].append(pos)

            supp_info = []
            for row_key in row.keys():
                if 'frame' != row_key and 'x' != row_key and 'y' != row_key and 'z' != row_key:
                    supp_info.append(row[row_key])
            locals_info[frame].append(supp_info)

        if video is None:
            max_t = np.max(list(locals.keys()))
        else:
            max_t = len(video)
        for t in np.arange(1, max_t+1):
            if t not in locals:
                locals[t] = [[]]
                locals_info[t] = [[]]
        for t in locals.keys():
            locals[t] = np.array(locals[t])
            locals_info[t] = np.array(locals_info[t])

        return locals, locals_info
    
    except Exception as e:
        sys.exit(f'Err msg: {e}')


def read_localization_columns(input_file:str):
    # Names (lower case) of the columns of a localization file after frame, x, y, z, in the order of the file:
    # the order in which read_localization returns the values of these columns for every spot.
    keys = [key.lower() for key in pd.read_csv(input_file, nrows=0).keys()]
    return [key for key in keys if key not in ('frame', 'x', 'y', 'z')]


def read_multiple_locs(input_files: list[str]):
    all_locs = {}
    all_locs_info ={}
    for input_file in input_files:
        loc, loc_info = read_localization(input_file)
        cur_t_steps = list(loc.keys())
        for cur_t in cur_t_steps:
            if cur_t in all_locs:
                all_locs[cur_t].extend(loc[cur_t])
                all_locs_info[cur_t].extend(loc_info[cur_t])
            else:
                all_locs[cur_t] = list(loc[cur_t])
                all_locs_info[cur_t] = list(loc_info[cur_t])
    
    for t in all_locs.keys():
        all_locs[t] = np.array(all_locs[t])
        all_locs_info[t] = np.array(all_locs_info[t])
    return all_locs, all_locs_info


def read_trajectory(file: str, andi_gt=False, pixel_microns=1.0, frame_rate=1.0) -> dict | list:
    """
    @params : filename(String), cutoff value(Integer)
    @return : dictionary of H2B objects(Dict)
    Read a single trajectory file and return the dictionary.
    key is consist of filename@id and the value is H2B object.
    Dict only keeps the histones which have the trajectory length longer than cutoff value.
    """
    filetypes = ['trxyt', 'trx', 'csv']
    # Check filetype.
    assert file.strip().split('.')[-1].lower() in filetypes
    # Read file and store the trajectory and time information in H2B object
    if file.strip().split('.')[-1].lower() in ['trxyt', 'trx']:
        localizations = {}
        tmp = {}
        try:
            with open(file, 'r', encoding="utf-8") as f:
                input = f.read()
            lines = input.strip().split('\n')
            for line in lines:
                temp = line.split('\t')
                x_pos = float(temp[1].strip()) * pixel_microns
                y_pos = float(temp[2].strip()) * pixel_microns
                z_pos = 0. * pixel_microns
                time_step = float(temp[3].strip()) * frame_rate
                if time_step in tmp:
                    tmp[time_step].append([x_pos, y_pos, z_pos])
                else:
                    tmp[time_step] = [[x_pos, y_pos, z_pos]]

            time_steps = np.sort(np.array(list(tmp.keys())))
            first_frame, last_frame = time_steps[0], time_steps[-1]
            steps = np.arange(int(np.round(first_frame * 100)), int(np.round(last_frame * 100)) + 1)
            for step in steps:
                if step/100 in tmp:
                    localizations[step] = tmp[step/100]
                else:
                    localizations[step] = []
            return localizations
        except Exception as e:
            print(f"Unexpected error, check the file: {file}")
            print(e)
    else:
        try:
            trajectory_list = []
            with open(file, 'r', encoding="utf-8") as f:
                input = f.read()
            lines = input.strip().split('\n')
            nb_traj = 0
            old_index = -999
            for line in lines[1:]:
                temp = line.split(',')
                index = int(float(temp[0].strip()))
                frame = int(float(temp[1].strip()))
                x_pos = float(temp[2].strip())
                y_pos = float(temp[3].strip())
                if andi_gt:
                    x_pos = float(temp[3].strip())
                    y_pos = float(temp[2].strip())
                if len(temp) > 4:
                    z_pos = float(temp[4].strip())
                else:
                    z_pos = 0.0

                if index != old_index:
                    nb_traj += 1
                    trajectory_list.append(TrajectoryObj(index=index, max_pause=5))
                    trajectory_list[nb_traj - 1].add_trajectory_position(frame * frame_rate, x_pos * pixel_microns, y_pos * pixel_microns, z_pos * pixel_microns)
                else:
                    trajectory_list[nb_traj - 1].add_trajectory_position(frame * frame_rate, x_pos * pixel_microns, y_pos * pixel_microns, z_pos * pixel_microns)
                old_index = index
            return trajectory_list
        except Exception as e:
            print(f"Unexpected error, check the file: {file}")
            print(e)


def read_h5(file):
    with pd.HDFStore(file) as hdf_store:
        metadata = hdf_store.get_storer('data').attrs.metadata
        df_read = hdf_store.get('data')
    df_read = df_read.dropna()
    convert_dict = {'state': int, 'frame': int, 'traj_idx': int}
    df_read = df_read.astype(convert_dict)
    if 'alpha' in df_read:
        df_read = df_read.rename(columns={"alpha": "H"})
        df_read['H'] /= 2.
    return df_read, metadata
