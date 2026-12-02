import os
import csv
import numpy as np
import pandas as pd


def video_base_name(video_path: str) -> str:
    """The name that the result files of a video start with: the file name of the video, cut at the first '.tif' and
    then at the first '.nd2' (video.tiff -> video, video.nd2 -> video). The C++ version uses the same rule, so both
    versions give their result files the same names (an ND2 video used to keep its ending here: video.nd2_loc.csv)."""
    return video_path.split('/')[-1].split('.tif')[0].split('.nd2')[0]


def save_report(data: list, path='', all=False) -> list:
    """
    @params : data(list), path(String), all(boolean)
    @return : list of saved report names(list)
    Save reports in a given path.
    """
    histones = {}
    report_names = []

    for chunked_data in data:
        histones |= chunked_data

    if not all:
        histone_names = list(histones.keys())
        filenames = set()
        for histone in histone_names:
            filenames.add(histone.split('\\')[-1].split('@')[0])

        for filename in filenames:
            h = {}
            for histone in histone_names:
                if filename in histone:
                    h[histone] = histones[histone]
            write_file_name = f'{path}/{filename}.csv'
            with open(write_file_name, 'w', newline='') as f:
                report_names.append(write_file_name)
                fieldnames = ['filename', 'h2b_id', 'predicted_class_id', 'predicted_class_name', 'probability',
                              'maximum_radius', 'first_x_position', 'first_y_position']
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()

                for i, key in enumerate(h):
                    trajectory = histones[key].get_trajectory()
                    first_x_pos = trajectory[0][0]
                    first_y_pos = trajectory[0][1]
                    file_name = histones[key].get_file_name()
                    h2b_id = histones[key].get_id()
                    pred_class_id = histones[key].get_predicted_label()
                    max_r = histones[key].get_max_radius()
                    proba = histones[key].get_predicted_proba()

                    pred_class_name = 'unidentified'
                    if pred_class_id == 0:
                        pred_class_name = 'Immobile'
                    if pred_class_id == 1:
                        pred_class_name = 'Hybrid'
                    if pred_class_id == 2:
                        pred_class_name = 'Mobile'

                    writer.writerow({'filename':file_name, 'h2b_id':h2b_id, 'predicted_class_id':pred_class_id,
                                     'predicted_class_name':pred_class_name, 'probability':proba, 'maximum_radius':max_r,
                                     'first_x_position':first_x_pos, 'first_y_position':first_y_pos})
    else:
        write_file_name = f'{path}/prediction_all.csv'
        with open(write_file_name, 'w', newline='') as f:
            report_names.append(write_file_name)
            fieldnames = ['filename', 'h2b_id', 'predicted_class_id', 'predicted_class_name', 'probability',
                          'maximum_radius', 'first_x_position', 'first_y_position']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for i, key in enumerate(histones):
                trajectory = histones[key].get_trajectory()
                first_x_pos = trajectory[0][0]
                first_y_pos = trajectory[0][1]
                file_name = histones[key].get_file_name()
                h2b_id = histones[key].get_id()
                pred_class_id = histones[key].get_predicted_label()
                max_r = histones[key].get_max_radius()
                proba = histones[key].get_predicted_proba()

                pred_class_name = 'unidentified'
                if pred_class_id == 0:
                    pred_class_name = 'Immobile'
                if pred_class_id == 1:
                    pred_class_name = 'Hybrid'
                if pred_class_id == 2:
                    pred_class_name = 'Mobile'

                writer.writerow({'filename': file_name, 'h2b_id': h2b_id, 'predicted_class_id': pred_class_id,
                                 'predicted_class_name': pred_class_name, 'probability': proba, 'maximum_radius': max_r,
                                 'first_x_position': first_x_pos, 'first_y_position': first_y_pos})
    return report_names


def write_model_info(training_model, path: str, history: list, nb_histones: int, date: str) -> str:
    """
    @params : model(tensorflow model object), path(String), history(list), nb_histones(Integer), data(String)
    @return : saved model name(String)
    Save the logs and the history of the model and return the model name.
    """
    new_model_num = 0
    try:
        if os.path.isdir(path):
            contents = os.listdir(path)
            for content in contents:
                if 'model' in content:
                    model_num = int(content.split('_')[0].split('model')[-1])
                    new_model_num = max(new_model_num, model_num)
            modelname = f'model{new_model_num + 1}'
        training_model.save(f'{path}/{modelname}')
    except Exception as e:
        print('Model directory creation err')
        print(e)

    with open(f'{path}/{modelname}/log.txt', 'w') as info_file:
        info_file.write(f'{date}, number of trained h2bs:{str(nb_histones)}\n')
        info_file.write(f'train history, test history, train_acc, test_acc\n')
        for line_num in range(len(history[0])):
            info_file.write(f'{str(history[0][line_num])}\t{str(history[1][line_num])}\t'
                            f'{str(history[2][line_num])}\t{str(history[3][line_num])}\n')
    return modelname


def write_trxyt(file: str, trajectory_list: list, pixel_microns=1.0, frame_rate=1.0):
    try:
        with open(file, 'w', encoding="utf-8") as f:
            input_str = ''
            for index, trajectory_obj in enumerate(trajectory_list):
                for (xpos, ypos, zpos), time in zip(trajectory_obj.get_positions(), trajectory_obj.get_times()):
                    input_str += f'{index}\t{xpos * pixel_microns:.5f}\t{ypos * pixel_microns:.5f}\t{time * frame_rate:.3f}\n'
            f.write(input_str)
    except Exception as e:
        print(f"Unexpected error, check the file: {file}")
        print(e)


def write_trxyt(file: str, trajectory_list: list, pixel_microns=1.0, frame_rate=1.0):
    try:
        with open(file, 'w', encoding="utf-8") as f:
            input_str = ''
            for index, trajectory_obj in enumerate(trajectory_list):
                for (xpos, ypos, zpos), time in zip(trajectory_obj.get_positions(), trajectory_obj.get_times()):
                    input_str += f'{index}\t{xpos * pixel_microns:.5f}\t{ypos * pixel_microns:.5f}\t{time * frame_rate:.3f}\n'
            f.write(input_str)
    except Exception as e:
        print(f"Unexpected error, check the file: {file}")
        print(e)


# Columns of the localization file after frame, x, y, z.
LOC_INFO_COLUMNS = ['xvar', 'yvar', 'rho', 'intensity', 'window_size', 'bg_median', 'bg_var', 'integrated_flux',
                    'amp', 'bg_fit', 'noise_sd']
# The same up to version 1.6.3 (norm_cst was the amplitude of the fit, intensity the amplitude + the frame background,
# both in the units of the normalised frame).
LOC_INFO_COLUMNS_UNTIL_1_6_3 = ['xvar', 'yvar', 'rho', 'norm_cst', 'intensity', 'window_size', 'bg_median', 'bg_var',
                                'integrated_flux']


def write_localization(output_dir, coords, all_pdfs, infos, bg_stats=None, s_min=0.0, frame_max_raw=None):
    # infos[frame][spot] = (x_var, y_var, rho, A, B, noise sd) from the sub-pixel fit: amplitude A of the Gaussian,
    # background B under the spot, standard deviation of the noise, in the units of the normalised frame.
    # Written per spot: intensity = A + B (the peak of the spot), amp = A, bg_fit = B, noise_sd.
    # With frame_max_raw (brightest raw pixel of each frame) and s_min (darkest raw pixel of the video) they are
    # written in camera units, as bg_median is: a level v becomes v * (frame_max_raw[frame] - s_min) + s_min,
    # an amplitude or a noise value v * (frame_max_raw[frame] - s_min). Without frame_max_raw they stay as they are.
    # bg_stats[frame][spot] = (bg_median, bg_var, integrated_flux) in raw ADU; None -> writes nan.
    lines = 'frame,x,y,z,' + ','.join(LOC_INFO_COLUMNS) + '\n'
    for frame, (coord, pdfs, info) in enumerate(zip(coords, all_pdfs, infos)):
        bg_frame = bg_stats[frame] if (bg_stats is not None and frame < len(bg_stats)) else None
        if frame_max_raw is not None:
            scale, level = float(frame_max_raw[frame] - s_min), s_min
        else:
            scale, level = 1.0, 0.0
        for spot_idx, (pos, spot_info, pdf) in enumerate(zip(coord, info, pdfs)):
            x_var, y_var, rho, amp = spot_info[:4]
            window_size = int(np.sqrt(len(pdf)))
            if len(spot_info) >= 6:
                bg_fit, noise_sd = spot_info[4], spot_info[5]
                peak_val = amp + bg_fit
            else:
                # no background or noise for this spot: the peak is read from the centre pixel of its fitted model
                bg_fit, noise_sd = float('nan'), float('nan')
                peak_val = pdf[int((len(pdf) - 1) / 2)]
            lines += f'{frame + 1}'
            if len(pos) == 3:
                lines += f',{pos[1]},{pos[0]},{pos[2]}'
            elif len(pos) == 2:
                lines += f',{pos[1]},{pos[0]},0.0'
            elif len(pos) == 1:
                lines += f',{pos[0]},0.0,0.0'
            else:
                print(f'Localization writing Err')
                raise Exception
            lines += f',{x_var},{y_var},{rho},{peak_val * scale + level},{window_size}'
            if bg_frame is not None and spot_idx < len(bg_frame):
                bgm, bgv, flux = bg_frame[spot_idx]
                lines += f',{bgm},{bgv},{flux}'
            else:
                lines += f',nan,nan,nan'
            lines += f',{amp * scale},{bg_fit * scale + level},{noise_sd * scale}'
            lines += f'\n'

    with open(f'{output_dir}_loc.csv', 'w') as f:
        f.write(lines)


def rewrite_localization(output_dir, coords, infos, columns=None):
    # Writes localizations that were read with read_localization back to a file. Every row of infos holds the
    # values of the columns after frame, x, y, z, in the order of the file they were read from, and is written
    # as it is. columns: the names of those columns. Without it the names follow from the number of values of
    # a row: 11 values = the columns written since version 1.6.4, fewer = those of earlier versions (a row of
    # 6 values is completed with nan for bg_median, bg_var and integrated_flux).
    nb_values = max([len(info_row) for frame in infos for info_row in infos[frame]], default=0)
    if columns is None:
        columns = LOC_INFO_COLUMNS if nb_values == len(LOC_INFO_COLUMNS) else LOC_INFO_COLUMNS_UNTIL_1_6_3
    columns = list(columns)
    lines = 'frame,x,y,z,' + ','.join(columns) + '\n'
    for frame in sorted(coords.keys()):
        coord = coords[frame]
        info = infos[frame]
        for (x, y, z), info_row in zip(coord, info):
            values = list(info_row[:len(columns)])
            values += ['nan'] * (len(columns) - len(values))
            lines += f"{frame}"
            lines += f",{x},{y},{z}"
            lines += ''.join(f",{value}" for value in values)
            lines += f"\n"
    with open(f"{output_dir}", 'w') as f:
        f.write(lines)


def write_trajectory(file: str, trajectory_list: list, intensity_of=None):
    # intensity_of: only for an interferometric video. A dictionary {(frame, index of the localization in that
    # frame): intensity} and {(frame, x, y): intensity}, the intensity being the fitted peak (A + B) of that
    # localization as written in the localization file (negative for a dark spot). The file then gets a last column
    # 'intensity'. A point is looked up by its localization; a trajectory that does not carry them (after
    # post-processing) by its frame and position; a point that is not found gets nan.
    try:
        with open(file, 'w', encoding="utf-8") as f:
            input_str = 'traj_idx,frame,x,y,z' + (',intensity' if intensity_of is not None else '') + '\n'
            for trajectory_obj in trajectory_list:
                positions, times = trajectory_obj.get_positions(), trajectory_obj.get_times()
                tuples = trajectory_obj.get_trajectory_tuples() if intensity_of is not None else []
                for point, ((xpos, ypos, zpos), time) in enumerate(zip(positions, times)):
                    input_str += f'{trajectory_obj.get_index()},{time},{xpos},{ypos},{zpos}'
                    if intensity_of is not None:
                        value = None
                        if len(tuples) == len(times):
                            value = intensity_of.get((int(tuples[point][0]), int(tuples[point][1])))
                        if value is None:
                            value = intensity_of.get((int(time), float(xpos), float(ypos)))
                        input_str += f',{value}' if value is not None else ',nan'
                    input_str += '\n'
            f.write(input_str)
    except Exception as e:
        print(f"Unexpected error, check the file: {file}")
        print(e)


def write_H_and_K(filepath: str, H_K_dict: dict):
    H_K_dict = pd.DataFrame(H_K_dict)
    H_K_dict.to_csv(filepath, index=False) 
    