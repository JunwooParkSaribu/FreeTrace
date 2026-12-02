import gc
import numpy as np
import tifffile
import concurrent.futures
from tqdm import tqdm
from FreeTrace.module import image_pad
from FreeTrace.module import psf_fit
from FreeTrace.module import noise_map
from FreeTrace.module import memory
from FreeTrace.module.data_save import write_localization, video_base_name
from FreeTrace.module.auxiliary import initialization, calibration_3d
from FreeTrace.module.image_module import draw_cross, make_loc_depth_image, read_tif, compute_background_stats, UnreadableVideo


def region_max_filter2(maps, window_size, thresholds, detect_range=0):
    indices = []
    if detect_range == 0:
        r_start_index = window_size[1] // 2
        col_start_index = window_size[0] // 2
    else:
        r_start_index = detect_range
        col_start_index = detect_range

    for _ in range(2):
        args_map = maps > thresholds.reshape(-1, 1, 1)
        maps = maps * args_map
        img_n, row, col = np.where(args_map == True)
        for n, r, c in zip(img_n, row, col):
            if maps[n, r, c] == np.max(maps[n, max(0, r-r_start_index):min(maps.shape[1]+1, r+r_start_index+1),
                                       max(0, c-col_start_index):min(maps.shape[2]+1, c+col_start_index+1)]) and maps[n, r, c] != 0:
                indices.append([n, r, c])
                maps[n, max(0, r - r_start_index):min(maps.shape[1] + 1, r + r_start_index + 1),
                max(0, c - col_start_index):min(maps.shape[2] + 1, c + col_start_index + 1)] = 0
    return indices


def region_max_filter(maps, window_sizes, thresholds, detect_range=0):
    indices = []
    nb_imgs = maps.shape[1]
    infos = [[] for _ in range(nb_imgs)]
    for i, (hmap, window_size) in enumerate(zip(maps, window_sizes)):
        args_map = hmap > thresholds[:, i].reshape(-1, 1, 1)
        maps[i] = hmap * args_map
        if detect_range == 0:
            r_start_index = window_size[1] // 2
            col_start_index = window_size[0] // 2
        else:
            r_start_index = detect_range
            col_start_index = detect_range
        img_n, row, col = np.where(args_map == True)
        for n, r, c in zip(img_n, row, col):
            if maps[i, n, r, c] == np.max(
                    maps[i, n, max(0, r - r_start_index):min(maps[i].shape[1] + 1, r + r_start_index + 1),
                    max(0, c - col_start_index):min(maps[i].shape[2] + 1, c + col_start_index + 1)]):
                infos[n].append([i, r, c, hmap[n][r][c]])
    maps = np.moveaxis(maps, 0, 1)
    for img_n, info in enumerate(infos):
        mask = np.zeros((maps.shape[2], maps.shape[3])).astype(np.uint8)
        if len(info) > 0:
            info = np.array(info)
            info = info[np.argsort(info[:, 3])[::-1]]
            for mol_info in info:
                if detect_range == 0:
                    extend = (window_sizes[int(mol_info[0])][0] - 1) // 2
                else:
                    extend = detect_range
                row_min = int(max(0, mol_info[1] - extend))
                row_max = int(min(mask.shape[0] - 1, mol_info[1] + extend))
                col_min = int(max(0, mol_info[2] - extend))
                col_max = int(min(mask.shape[1] - 1, mol_info[2] + extend))
                if mask[int(mol_info[1])][int(mol_info[2])] != 1:
                    indices.append([img_n, int(mol_info[1]), int(mol_info[2]), int(window_sizes[int(mol_info[0])][0])])
                    mask[row_min:row_max, col_min:col_max] = 1
    return np.array(indices)


# DEPRECATED: deflation.
# Deflation (subtracting the fitted spots from the images, then detecting again) is deprecated. Keep deflation=0
# (the default). Its code is kept as it is and is neither maintained nor tested: subtract_pdf(), the backward loop
# of localization() ("for df_loop in range(deflation_loop_backward)"), DEFLATION_LOOP_IN_BACKWARD and the
# "deflation" argument of run() and run_process(). Do not modify, extend, optimise or test this code, and do not
# take it into account when the localization is changed.
def subtract_pdf(ext_imgs, pdfs, indices, window_size, bg_means, extend):
    for pdf, (n, r, c) in zip(pdfs, indices):
        bg = (np.ones(pdf.shape) * bg_means[n]).reshape(window_size)
        pdf = np.ascontiguousarray(pdf).reshape(window_size)
        row_indice = np.array([r - int((window_size[1]-1)/2), r + int((window_size[1]-1)/2)], dtype=np.intc) + int(extend/2)
        col_indice = np.array([c - int((window_size[0]-1)/2), c + int((window_size[0]-1)/2)], dtype=np.intc) + int(extend/2)
        ext_imgs[n, row_indice[0]:row_indice[1] + 1, col_indice[0]:col_indice[1] + 1] -= pdf
        ext_imgs[n, row_indice[0]:row_indice[1] + 1, col_indice[0]:col_indice[1] + 1] = (
            np.maximum(ext_imgs[n, row_indice[0]:row_indice[1]+1, col_indice[0]:col_indice[1]+1], bg))
        ext_imgs[n] = image_pad.boundary_smoothing(ext_imgs[n], row_indice, col_indice)
    return np.array(ext_imgs)


def gauss_psf(window_sizes, radi):
    gauss_grid_window = []
    for window_size, radius in zip(window_sizes, radi):
        x_subpixel = np.arange(window_size[0]) + .5
        y_subpixel = np.arange(window_size[1]) + .5
        center_x = window_size[0] / 2.
        center_y = window_size[1] / 2.
        base_vals = np.ones((window_size[1], window_size[0], 2)) * np.array([center_x, center_y])
        gauss_psf_vals = np.stack(np.meshgrid(x_subpixel, y_subpixel), -1)
        gauss_psf_vals = np.exp(-(np.sum((gauss_psf_vals - base_vals)**2, axis=2))
                                /(2*(radius**2))) / (np.sqrt(np.pi) * radius)
        gauss_grid_window.append(np.array(gauss_psf_vals, dtype=np.float32))
    return gauss_grid_window


def indice_filtering(indices, window_sizes, img_shape, extend):
    masks = np.zeros(img_shape)
    win_masks = [[[[] for _ in range(img_shape[2])] for _ in range(img_shape[1])] for _ in range(img_shape[0])]
    for indexx, wins in zip(indices[::-1], window_sizes[::-1]):
        for index in indexx:
            masks[index[0], index[1], index[2]] += 1
            win_masks[index[0]][index[1]][index[2]].append(wins[0])
    ret_indices = check_masks_overlaps(masks, win_masks, extend, window_sizes)
    return ret_indices


def check_masks_overlaps(masks, window_masks, extend, window_sizes):
    nb_window_sizes = len(window_sizes)
    w_size_dict = {ws[0]: i for i, ws in enumerate(window_sizes)}
    all_groups = []
    for img_n, (mask, window_mask) in enumerate(zip(masks, window_masks)):
        groups = []
        overlay_mask = np.zeros_like(mask, dtype=np.uint8)
        rs, cs = np.where(mask >= 1)
        if len(rs) == 0:
            continue

        coords = np.vstack((rs, cs)).T
        while 1:
            group = [[] for _ in range(nb_window_sizes)]
            selected_args = []
            piv_coord = coords[0]

            for window_size in window_mask[piv_coord[0]][piv_coord[1]]:
                group[w_size_dict[window_size]].append([img_n, piv_coord[0] + extend, piv_coord[1] + extend, window_size])
                row_min = max(0, piv_coord[0] - (window_size // 2))
                row_max = min(mask.shape[0] - 1, piv_coord[0] + (window_size // 2))
                col_min = max(0, piv_coord[1] - (window_size // 2))
                col_max = min(mask.shape[1] - 1, piv_coord[1] + (window_size // 2))
                overlay_mask[row_min: row_max+1, col_min: col_max+1] += 1

            explorer_coords = coords[1:].copy()
            while 1:
                group_added = 0
                for selected_index, coord in enumerate(explorer_coords):
                    if selected_index in selected_args:
                        continue
                    if overlay_mask[coord[0]][coord[1]] >= 1:
                        selected_args.append(selected_index)
                        for window_size in window_mask[coord[0]][coord[1]]:
                            row_min = max(0, coord[0] - (window_size // 2))
                            row_max = min(mask.shape[0] - 1, coord[0] + (window_size // 2))
                            col_min = max(0, coord[1] - (window_size // 2))
                            col_max = min(mask.shape[1] - 1, coord[1] + (window_size // 2))
                            overlay_mask[row_min: row_max + 1, col_min: col_max + 1] += 1
                            group[w_size_dict[window_size]].append([img_n, coord[0] + extend, coord[1] + extend, window_size])
                            group_added += 1

                if group_added == 0:
                    groups.append(group)
                    break
            selected_args = np.array(selected_args) + 1
            selected_args = np.append(selected_args, 0).astype(np.uint32)
            coords = np.delete(coords, selected_args, axis=0)
            if len(coords) == 0:
                break
        all_groups.extend(groups)
    return all_groups


def localization(imgs: np.ndarray, bgs, f_gauss_grids, b_gauss_grids, *args):
    pass_to_multi = False
    single_winsizes = args[0]
    single_radius = args[1]
    single_thresholds = args[2]
    multi_winsizes = args[3]
    multi_thresholds = args[5]
    p0=args[6]
    shift=args[7]
    decomp_n=args[8]
    deflation_loop_backward = args[10]  # DEPRECATED (deflation): 0 by default. See the note above subtract_pdf().
    extend = multi_winsizes[-1][0]*4

    coords = [[] for _ in range(imgs.shape[0])]
    reg_pdfs = [[] for _ in range(imgs.shape[0])]
    reg_infos = [[] for _ in range(imgs.shape[0])]
    bg_means = bgs[multi_winsizes[0][0]][:, 0]
    extended_imgs = np.zeros((imgs.shape[0], imgs.shape[1] + extend, imgs.shape[2] + extend), dtype=np.float32)
    extended_imgs[:, int(extend/2):int(extend/2) + imgs.shape[1], int(extend/2):int(extend/2) + imgs.shape[2]] += imgs
    extended_imgs_copy = extended_imgs.copy()
    extended_imgs = image_pad.add_block_noise(extended_imgs, extend)

    while True:
        all_crop_imgs = {ws[0]: None for ws in single_winsizes}
        win_s_dict = {}
        for ws in single_winsizes:
            win_s_dict[ws[0]] = []

        if pass_to_multi:
            # DEPRECATED (deflation): this backward loop is skipped when deflation is 0. See the note above subtract_pdf().
            for df_loop in range(deflation_loop_backward):
                h_maps = []
                for g_grid, window_size in zip(b_gauss_grids, multi_winsizes):
                    if CUDA:
                        crop_imgs, cp_type = gpu_module.image_cropping(extended_imgs, extend, window_size[0], window_size[1], shift=shift)
                        bg_squared_sums = window_size[0] * window_size[1] * bg_means**2
                        c = gpu_module.likelihood(crop_imgs, g_grid, bg_squared_sums, bg_means, window_size[0], window_size[1])
                        if cp_type:
                            crop_imgs = crop_imgs.get()
                    else:
                        crop_imgs = image_pad.image_cropping(extended_imgs, extend, window_size[0], window_size[1], shift=shift)
                        bg_squared_sums = window_size[0] * window_size[1] * bg_means**2
                        c = image_pad.likelihood(crop_imgs, g_grid, bg_squared_sums, bg_means, window_size[0], window_size[1])

                    h_map = np.array(image_pad.mapping(c, imgs.shape[0], imgs.shape[1], imgs.shape[2], shift))
                    h_map = h_map * (multi_winsizes[0][0]**2 / window_size[0]**2)
                    h_maps.append(h_map)
                h_maps = np.array(h_maps)

                """
                plt.figure()
                plt.imshow(imgs[0])
                plt.figure()
                plt.imshow(extended_imgs[0])
                for hm in h_maps:
                    plt.figure()
                    plt.imshow(hm[0], vmin=0., vmax=1.)
                plt.figure()
                plt.imshow(extended_imgs[0])
                plt.show()
                """

                back_indices = [[] for _ in range(multi_thresholds.shape[1])]
                for backward_index in range(multi_thresholds.shape[1]-1, -1, -1):
                    back_indices[backward_index] = region_max_filter2(h_maps[backward_index], multi_winsizes[backward_index],
                                                                      multi_thresholds[:, backward_index], detect_range=shift)
                reregress_indice = indice_filtering(back_indices, multi_winsizes, imgs.shape, int(extend/2))
                regress_imgs_copy = extended_imgs.copy()
                for regress_comp_set in reregress_indice:
                    loss_vals = []
                    selected_dt = []
                    for win_s_set in regress_comp_set:
                        regress_imgs = []
                        bg_regress = []
                        for regress_index in win_s_set:
                            ws = regress_index[3]
                            regress_imgs.append(regress_imgs_copy[regress_index[0],
                                                regress_index[1] - int((regress_index[3] - 1) / 2):regress_index[1] + int(
                                                    (regress_index[3] - 1) / 2) + 1,
                                                regress_index[2] - int((regress_index[3] - 1) / 2):regress_index[2] + int(
                                                    (regress_index[3] - 1) / 2) + 1])
                            bg_regress.append(bgs[ws][regress_index[0]])
                        regress_imgs = np.array(regress_imgs)

                        if len(regress_imgs) > 0:
                            ############ FORCE BOUNDARY TO MIN ############
                            #min_tmp = np.min(regress_imgs, axis=(1, 2)).reshape(-1, 1)
                            #regress_imgs[:,:,0] = min_tmp
                            #regress_imgs[:,:,-1] = min_tmp
                            #regress_imgs[:,0,:] = min_tmp
                            #regress_imgs[:,-1,:] = min_tmp
                            ###############################################
                            pdfs, xs, ys, x_vars, y_vars, amps, rhos = image_regression(regress_imgs, bg_regress,
                                                                                        (ws, ws), p0=p0, decomp_n=decomp_n)

                            penalty = 0
                            for x_var, y_var, rho, dx, dy in zip(x_vars, y_vars, rhos, xs, ys):
                                if x_var < 0 or y_var < 0 or x_var > 3*ws or y_var > 3*ws or rho > 1 or rho < -1:
                                    penalty += 1e6
                            regressed_imgs = []
                            for regress_index, dx, dy in zip(win_s_set, xs, ys):
                                reged_img = regress_imgs_copy[regress_index[0],
                                            regress_index[1] - int((ws - 1) / 2) + int(np.round(dy)):
                                            regress_index[1] + int((ws - 1) / 2) + int(np.round(dy)) + 1,
                                            regress_index[2] - int((ws - 1) / 2) + int(np.round(dx)):
                                            regress_index[2] + int((ws - 1) / 2) + int(np.round(dx)) + 1]
                                if reged_img.shape == (ws, ws):
                                    regressed_imgs.append(reged_img)
                            regressed_imgs = np.array(regressed_imgs)
                            selected_dt.append([pdfs, xs, ys, x_vars, y_vars, rhos, amps])
                            if regressed_imgs.shape != (pdfs.reshape(regress_imgs.shape)).shape:
                                ## x_var or y_var is (-)
                                loss_vals.append(penalty)
                            else:
                                loss = np.mean(np.sort(np.mean(np.log(abs(regressed_imgs - pdfs.reshape(regress_imgs.shape))), axis=0).
                                                       flatten())[::-1][:multi_winsizes[0][0] * multi_winsizes[0][1]]) + penalty
                                loss_vals.append(loss)
                        else:
                            selected_dt.append([0, 0, 0, 0, 0, 0, 0])
                            loss_vals.append(1e3)

                    if np.sum(np.array(loss_vals) < 0.) >= 1:
                        selec_arg = np.argmin(loss_vals)
                        pdfs, xs, ys, x_vars, y_vars, rhos, amps = selected_dt[selec_arg]
                        infos = np.array(regress_comp_set[selec_arg])
                        ns = infos[:, 0]
                        rs = infos[:, 1]
                        cs = infos[:, 2]
                        ws = infos[:, 3][0]
                        for n, r, c, dx, dy, pdf, x_var, y_var, rho, amp in zip(ns, rs, cs, xs, ys, pdfs, x_vars, y_vars, rhos, amps):
                            r -= int(extend/2)
                            c -= int(extend/2)
                            if r+dy <= -1 or r+dy >= imgs.shape[1] or c+dx <= -1 or c+dx >= imgs.shape[2]:
                                continue
                            x_coord = max(0, min(r+dy, imgs.shape[1]-1))
                            y_coord = max(0, min(c+dx, imgs.shape[2]-1))
                            z_coord = 0.0
                            coords[n].append([x_coord, y_coord, z_coord])
                            reg_pdfs[n].append(pdf)
                            reg_infos[n].append([x_var, y_var, rho, amp])
                        if df_loop < deflation_loop_backward - 1:
                            del_indices = np.round(np.array([ns, rs+ys, cs+xs])).astype(int).T
                            extended_imgs = subtract_pdf(extended_imgs, pdfs, del_indices, (ws, ws), bg_means, extend=0)
            return coords, reg_pdfs, reg_infos

        else:
            h_maps = []
            #total_before_time = timer()
            for g_grid, window_size in zip(f_gauss_grids, single_winsizes):      
                if CUDA:
                    crop_imgs, cp_type = gpu_module.image_cropping(extended_imgs, extend, window_size[0], window_size[1], shift=shift)
                    i_raw, centre, g_bar = gpu_module.window_values(crop_imgs, g_grid)
                    if cp_type:
                        crop_imgs = crop_imgs.get()
                else:
                    crop_imgs = np.array(image_pad.image_cropping(extended_imgs, extend, window_size[0], window_size[1], shift=shift), dtype=np.float32)
                    i_raw, centre, g_bar = noise_map.window_values(crop_imgs, g_grid)
                # The fitted height of every window against the noise of the image, measured from the image itself.
                c = noise_map.likelihood_noise(i_raw, centre, g_bar, imgs, extended_imgs, extend, int(window_size[0]), shift)

                all_crop_imgs[window_size[0]] = crop_imgs
                h_map = np.array(image_pad.mapping(c, imgs.shape[0], imgs.shape[1], imgs.shape[2], shift))
                h_map = h_map * (single_winsizes[0][0]**2 / window_size[0]**2)
                h_maps.append(h_map)
            h_maps = np.array(h_maps)
            #print(f'{"h_map calcul":<35}:{(timer() - total_before_time):.2f}s')
            
            """
            import matplotlib.pyplot as plt
            import glob
            print(extended_imgs.shape, h_maps.shape)
            print('threshold:, ',single_thresholds)
            for get in range(extended_imgs.shape[0]):
                fig, axs = plt.subplots(1, 2, figsize=(8, 4))
                axs[0].imshow(extended_imgs[get], cmap='gray')
                axs[1].imshow(h_maps[0][get], cmap='gray')
                plt_idx = len(glob.glob('tempo/*.png'))
                axs[0].set_xticks([], [])
                axs[0].set_yticks([], [])
                axs[1].set_xticks([], [])
                axs[1].set_yticks([], [])
                plt.tight_layout()
                plt.savefig(f'tempo/{plt_idx}.png')
                plt.close('all')
            """
            
            indices = region_max_filter(h_maps, single_winsizes, single_thresholds, detect_range=shift)
            if len(indices) != 0:
                for n, r, c, ws in indices:
                    win_s_dict[ws].append([all_crop_imgs[ws][n]
                                           [int((r//shift) * (imgs.shape[2]//shift) + (c//shift))],
                                           bgs[ws][n], n, r, c])
                ws = single_winsizes[0][0]
                if len(win_s_dict[ws]) != 0:
                    err_indice = []
                    nb_calc = len(win_s_dict[ws])
                    win_s_dict[ws] = np.array(win_s_dict[ws], dtype=np.object_)
                    regress_imgs = np.array([win_s_dict[ws][i][0] for i in range(nb_calc)])
                    bg_regress = np.array([win_s_dict[ws][i][1] for i in range(nb_calc)])
                    ns = np.array([win_s_dict[ws][i][2] for i in range(nb_calc)])
                    rs = np.array([win_s_dict[ws][i][3] for i in range(nb_calc)])
                    cs = np.array([win_s_dict[ws][i][4] for i in range(nb_calc)])

                    # Warning
                    #min_local_val = np.array([np.min(regress_imgs, axis=1) for _ in range(ws)]).T
                    regress_imgs = regress_imgs.reshape(-1, ws, ws)
                    #regress_imgs[:, :, 0] = min_local_val
                    #regress_imgs[:, :, -1] = min_local_val
                    #regress_imgs[:, 0, :] = min_local_val
                    #regress_imgs[:, -1, :] = min_local_val
                    

                    pdfs, xs, ys, x_vars, y_vars, amps, rhos, bg_fits, noise_sds = image_regression(
                        regress_imgs, bg_regress, (ws, ws), p0=p0, decomp_n=decomp_n,
                        psf_sigma=single_radius[0], with_background=True)
                    for err_i, (x_var, y_var, rho) in enumerate(zip(x_vars, y_vars, rhos)):
                        if x_var < 0 or y_var < 0 or x_var > 3*ws or y_var > 3*ws or rho > 1 or rho < -1:
                            err_indice.append(err_i)

                    if len(err_indice) == len(pdfs):
                        #print(f'IMPOSSIBLE REGRESSION(MINUS VAR): {err_indice}\nWindow_size:{ws}')
                        pass_to_multi = True
                    else:
                        pdfs = np.delete(pdfs, err_indice, 0)
                        xs = np.delete(xs, err_indice, 0)
                        ys = np.delete(ys, err_indice, 0)
                        x_vars = np.delete(x_vars, err_indice, 0)
                        y_vars = np.delete(y_vars, err_indice, 0)
                        ns = np.delete(ns, err_indice, 0)
                        rs = np.delete(rs, err_indice, 0)
                        cs = np.delete(cs, err_indice, 0)
                        rhos = np.delete(rhos, err_indice, 0)  # MODIFIED 11/03/2026
                        amps = np.delete(amps, err_indice, 0)  # MODIFIED 11/03/2026
                        bg_fits = np.delete(bg_fits, err_indice, 0)
                        noise_sds = np.delete(noise_sds, err_indice, 0)
                        for n, r, c, dx, dy, pdf, x_var, y_var, rho, amp, bg_fit, noise_sd in zip(
                                ns, rs, cs, xs, ys, pdfs, x_vars, y_vars, rhos, amps, bg_fits, noise_sds):
                            if r+dy <= -1 or r+dy >= imgs.shape[1] or c+dx <= -1 or c+dx >= imgs.shape[2]:
                                continue
                            x_coord = max(0, min(r+dy, imgs.shape[1]-1))
                            y_coord = max(0, min(c+dx, imgs.shape[2]-1))
                            z_coord = 0.0
                            coords[n].append([x_coord, y_coord, z_coord])
                            reg_pdfs[n].append(pdf)
                            # amplitude A, background B and noise of the fit, in the units of the normalised frame
                            reg_infos[n].append([x_var, y_var, rho, amp, bg_fit, noise_sd])
                        del_indices = np.round(np.array([ns, rs+ys, cs+xs])).astype(int).T

                        #extended_imgs_copy = extended_imgs.copy()
                        # DEPRECATED (deflation): the subtracted images are used only by the backward (deflation) loop.
                        extended_imgs = subtract_pdf(extended_imgs, pdfs, del_indices, (ws, ws), bg_means, extend)
                        """
                        print('\ntreshold:', single_thresholds)
                        plt.figure('before subtraction', figsize=(8, 8))
                        #print(del_indices)
                        for n, x, y in del_indices:
                            if n==get:
                                #print(n, x, y, extend)
                        
                                plt.scatter(y +int(extend/2), x+int(extend/2) ,c='red')
       
                        plt.imshow(extended_imgs_copy[get])
                        extended_imgs = subtract_pdf(extended_imgs, pdfs, del_indices, (ws, ws), bg_means, extend)
                        plt.figure('after subtraction', figsize=(8, 8))
                        plt.imshow(extended_imgs[get])
                        plt.show()
                        """
                        
                        
            pass_to_multi = True  # forbid deflation loop.
            #if np.allclose(extended_imgs_copy, extended_imgs, atol=1e-2) or len(indices) == 0 or single_winsizes[0][0] not in indices[:, 3]:
            #    pass_to_multi = True


def image_regression(imgs, bgs, window_size, p0, decomp_n, amp=0, repeat=5, psf_sigma=None, with_background=False):
    """
    Sub-pixel fit of the detected spots: an elliptical Gaussian on a flat background, fitted by least squares to
    the pixel values of the window of each spot (see FreeTrace/module/psf_fit.py).

    imgs: the window of every spot (window_size pixels each).
    psf_sigma: PSF width given by the user. If None, the width that goes with the window, (window_size // 2) / 2.
    bgs, p0, decomp_n, amp and repeat belonged to the fit used up to version 1.6.3. They are ignored, and kept so
    that calls written for it still work.

    Returns, per spot: the fitted model at every pixel of the window, x and y (offsets of the centre from the
    centre pixel, x along the columns), x_var, y_var, the amplitude A and rho. With with_background=True also the
    background B and the standard deviation of the noise. A spot without a credible fit has x_var = y_var = -100.
    """
    imgs = np.asarray(imgs).reshape([-1, window_size[1], window_size[0]])
    if psf_sigma is None:
        psf_sigma = (window_size[0] // 2) / 2.
    fit = psf_fit.fit_spots(imgs, psf_sigma)
    x_vars = np.where(fit['rejected'], -100., fit['x_var'])
    y_vars = np.where(fit['rejected'], -100., fit['y_var'])
    pdfs = fit['model'].reshape(len(imgs), window_size[0] * window_size[1])
    if with_background:
        return pdfs, fit['x'], fit['y'], x_vars, y_vars, fit['amp'], fit['rho'], fit['bg'], fit['noise_sd']
    return pdfs, fit['x'], fit['y'], x_vars, y_vars, fit['amp'], fit['rho']


def make_red_circles(imgs, localized_xys, hstack=False):
    if hstack:
        original_imgs = imgs.copy()
    stacked_imgs = []
    for img_n, coords in enumerate(localized_xys):
        xy_cum = []
        for center_coord in coords:
            x, y = int(round(center_coord[0])), int(round(center_coord[1]))
            if (x, y) in xy_cum:
                imgs[img_n] = draw_cross(imgs[img_n], x, y, (0, 0, 1))
            else:
                imgs[img_n] = draw_cross(imgs[img_n], x, y, (1, 0, 0))
            xy_cum.append((x, y))
        if hstack:
            stacked_imgs.append(np.hstack((original_imgs[img_n], imgs[img_n])))
        else:
            stacked_imgs.append(imgs[img_n])
    return np.array(stacked_imgs, dtype=np.uint8)


def visualilzation(output_dir, images, localized_xys, hstack=False):
    # the same 8-bit frames as before, made one frame at a time (the video was held three times in single precision)
    orignal_imgs_3ch = np.empty(tuple(images.shape) + (3,), dtype=np.uint8)
    for frame_index in range(len(images)):
        orignal_imgs_3ch[frame_index] = (images[frame_index] * 255).astype(np.uint8)[..., None]
    stacked_img = make_red_circles(orignal_imgs_3ch, localized_xys, hstack)
    tifffile.imwrite(f'{output_dir}_locvideo.tiff', data=stacked_img, imagej=True)


BLANK_FRAMES = 0    # frames met by background() that hold the same value in every pixel; see blank_frames_message()


def blank_frames_message():
    """The sentence about the blank frames met since the last call ('' when there was none); the count starts again."""
    global BLANK_FRAMES
    count, BLANK_FRAMES = BLANK_FRAMES, 0
    if count < 1:
        return ''
    return f'{count} frame(s) hold (almost) the same value in every pixel (blank frames?): nothing is localized in them.'


def blank_frames(imgs):
    """How many of these frames hold (almost) the same value in every pixel, read as background() reads a frame:
    divided by its largest value and cut to steps of 0.01, all its pixels are equal."""
    with np.errstate(divide='ignore', invalid='ignore'):
        scaled = np.asarray(imgs) / np.max(imgs, axis=(1, 2)).reshape(-1, 1, 1)
        steps = (scaled.reshape(scaled.shape[0], -1) * 100).astype(np.uint8)
    return int((steps.max(axis=1) == steps.min(axis=1)).sum())


def background(imgs, window_sizes, alpha):
    global BLANK_FRAMES
    with np.errstate(divide='ignore', invalid='ignore'):        # a black frame: 0 / 0, handled below
        imgs = imgs / np.max(imgs, axis= (1,2)).reshape(-1, 1, 1)
    bins = 0.01
    bgs = {}
    bg_means = []
    bg_stds = []
    with np.errstate(invalid='ignore'):
        bg_intensities = (imgs.reshape(imgs.shape[0], imgs.shape[1] * imgs.shape[2]) * 100).astype(np.uint8) / 100
    empty_frames = 0
    for i in range(len(bg_intensities)):
        args = np.arange(len(bg_intensities[i]))
        post_mask_args = args.copy()
        for _ in range(3):
            it_hist, bin_width = np.histogram(bg_intensities[i][post_mask_args], bins=np.arange(0, np.max(bg_intensities[i][post_mask_args]) + bins, bins))
            if len(it_hist) < 1:
                break
            mask_sums_mode = (np.argmax(it_hist) * bins + (bins / 2))
            mask_std = np.std(bg_intensities[i][post_mask_args])
            kept = np.array([arg for arg, val in zip(args, bg_intensities[i]) if
                             (mask_sums_mode - 3. * mask_std) < val < (mask_sums_mode + 3. * mask_std)], dtype=np.int64)
            if len(kept) < 1:
                break
            post_mask_args = kept
        it_data = bg_intensities[i][post_mask_args]
        bg_means.append(np.mean(it_data))
        bg_stds.append(np.std(it_data))
        if not np.std(bg_intensities[i]) > 0:
            empty_frames += 1
    # A frame whose pixels are all equal (a black or blank frame) has nothing to localize; the run goes on, and says
    # it once at the end (blank_frames_message).
    BLANK_FRAMES += empty_frames
    bg_means = np.array(bg_means)
    bg_stds = np.array(bg_stds)

    for window_size in window_sizes:
        bg = np.ones((bg_intensities.shape[0], window_size[0] * window_size[1]), dtype=np.float32)
        bg *= bg_means.reshape(-1, 1)
        bgs[window_size[0]] = bg

    with np.errstate(divide='ignore', invalid='ignore'):
        thresholds = np.array(1/(bg_means**2 / bg_stds**2)) * 2.0
        thresholds = np.maximum(thresholds, np.ones_like(thresholds) * 1.0)
    for th_i in range(len(thresholds)):
        if np.isnan(thresholds[th_i]):
            thresholds[th_i] = 1.0
    return bgs, thresholds * alpha


def intensity_distribution(images, reg_pdfs, xyz_coords, reg_infos, sigma=3.5):
    new_pdfs = []
    new_coords = []
    new_infos = []
    for img_n, (pdfs, xyz_coord, infos) in enumerate(zip(reg_pdfs, xyz_coords, reg_infos)):
        if len(pdfs) < 1:
            continue
        new_pdf_tmp = pdfs.copy()
        new_xyz_coord_tmp = xyz_coord.copy()
        new_reg_tmp = infos.copy()
        max_pdf_vals = []

        for pdf, xy, info in zip(pdfs, xyz_coord, infos):
            max_pdf_vals.append(np.max(images[img_n,
                                       max(0, int(np.round(xy[0])) - 1): min(images[img_n].shape[0], int(np.round(xy[0])) + 2),
                                       max(0, int(np.round(xy[1])) - 1): min(images[img_n].shape[1], int(np.round(xy[1])) + 2)]))

        max_pdf_vals = np.array(max_pdf_vals)
        bin_edgs = np.arange(0, np.max(max_pdf_vals) + 0.05, 0.025)
        max_pdf_vals_hist = np.histogram(max_pdf_vals, bins=bin_edgs)
        mode_sigma = (bin_edgs[:-1] + 0.025)[np.argmax(max_pdf_vals_hist[0])] + sigma * np.std(max_pdf_vals)

        for i, max_pdf_val in enumerate(max_pdf_vals):
            if max_pdf_val > mode_sigma:
                new_pdf_tmp.append(pdfs[i])
                new_xyz_coord_tmp.append(xyz_coord[i])
                new_reg_tmp.append(infos[i])
        new_pdfs.append(new_pdf_tmp)
        new_coords.append(new_xyz_coord_tmp)
        new_infos.append(new_reg_tmp)
    return new_pdfs, new_coords, new_infos


PSF_WINDOW_SIGMAS = 3  # The sliding window covers the PSF up to this many standard deviations on each side.
DEFAULT_PSF_SIGMA = 1.0  # PSF width (1 standard deviation, in pixels) used when the user gives none.
MAX_PSF_SIGMA = 1000  # Largest PSF width accepted, in pixels.
PSF_SIGMA_ERROR = "Invalid psf_sigma '{}': the PSF width must be a number of pixels above 0 and at most 1000 (for example 1.0)."


def valid_psf_sigma(psf_sigma):
    # A PSF width is accepted when it is a number above 0 and at most MAX_PSF_SIGMA pixels.
    return (isinstance(psf_sigma, (int, float, np.integer, np.floating)) and not isinstance(psf_sigma, bool)
            and 0 < psf_sigma <= MAX_PSF_SIGMA)


def window_from_psf_sigma(psf_sigma):
    # Size of the sliding window (odd number of pixels) that contains a PSF of the given width.
    if not valid_psf_sigma(psf_sigma):
        raise ValueError(PSF_SIGMA_ERROR.format(psf_sigma))
    return max(5, 2 * int(np.ceil(PSF_WINDOW_SIGMAS * float(psf_sigma))) + 1)


def params_gen(win_s, psf_sigma=None):
    assert type(win_s) is int
    if win_s < 5:
        win_s = 5
    if win_s % 2 == 0:
        win_s += 1

    single_winsizes = [(win_s, win_s)]
    multi_winsizes = [(win_s-2, win_s-2), (win_s, win_s), (win_s+2, win_s+2)]
    single_radius = [((r[0]//2) / 2.) for r in single_winsizes]
    multi_radius = [((r[0]//2) / 2.) for r in multi_winsizes]
    if psf_sigma is not None:
        # PSF width given by the user: the template has this width, it does not follow the window size.
        single_radius = [float(psf_sigma) for _ in single_winsizes]
    return single_winsizes, single_radius, multi_winsizes, multi_radius


def main_process(imgs, forward_gauss_grids, backward_gauss_grids, *args):
    global BLANK_FRAMES
    args = list(args)
    if CUDA:
        bgs, thresholds = gpu_module.background(imgs, window_sizes=args[3], alpha=args[9])
        BLANK_FRAMES += blank_frames(imgs)      # (background() counts them itself on the CPU path)
    else:
        bgs, thresholds = background(imgs, window_sizes=args[3], alpha=args[9])

    if args[2] is None:
        # The detection threshold as the user gives it: the noise of the image is already in the likelihood.
        args[2] = np.ones((len(imgs), len(args[0]))) * args[9]
    else:
        args[2] = np.ones((len(imgs), len(args[0]))) * args[2]
    if args[5] is None:
        args[5] = np.array([thresholds for _ in range(len(args[3]))]).T
    else:
        args[5] = np.ones((len(imgs), len(args[3]))) * args[5]

    xyz_coord, pdf, info = localization(imgs, bgs, forward_gauss_grids, backward_gauss_grids, *args)
    return xyz_coord, pdf, info


# ---------------------------------------------------------------------------------------------------------------
# Interferometric videos.
# The spots of such a video are bright OR dark on a background near zero, and a particle can change its sign from
# frame to frame. The detection and the fit above look for bright spots only, and they are not changed: the frames
# are handed to them twice, as they are (bright spots) and with their sign flipped (the dark spots then show as
# bright ones). What follows is that pre-processing and the post-processing of the two results: the spots that the
# detection sees only because of something of the other sign beside them are taken out (remove_shadows(), then
# median_check()).
# ---------------------------------------------------------------------------------------------------------------
SHADOW_SHARE = 0.5    # see remove_shadows()
SHADOW_CLEAR = 12.0   # see remove_shadows()
MEDIAN_SHARE = 0.5    # see median_check()


def is_interferometric(lowest_raw_value):
    """A video that holds negative values is taken as an interferometric video."""
    return bool(lowest_raw_value < 0)


def flipped(frames):
    """The frames with their sign flipped. The frames come scaled to 0..1, so 1 - frame is the flipped frame on the
    same scale (the detection and the fit do not depend on a constant added to a frame)."""
    return np.float32(1.0) - frames


def dark_spots_to_original(infos):
    """The fit results of the sweep on the flipped frames, expressed in the frames as they are. A spot fitted in the
    flipped frame as B' + A' g(x, y) is (1 - B') - A' g(x, y) in the frame as it is: its amplitude is -A' (a dark
    spot has a negative amplitude) and its background 1 - B'. Widths, rho and the noise do not change."""
    return [[[v[0], v[1], v[2], -v[3], 1.0 - v[4], v[5]] + list(v[6:]) for v in frame] for frame in infos]


def _fitted_gaussian(rows, cols, row, col, x_var, y_var, rho):
    """The fitted Gaussian of a spot, with height 1, at the pixels rows x cols (x = column, y = row, as in the fit)."""
    dx = cols[None, :] - col
    dy = rows[:, None] - row
    k = max(1.0 - rho * rho, 1e-12)
    return np.exp(-(dx * dx / x_var + dy * dy / y_var - 2.0 * rho * dx * dy / np.sqrt(x_var * y_var)) / (2.0 * k))


def _matched_height(values, shape):
    """The height of `shape` that best matches `values` when a constant level is fitted together with it (least
    squares): sum((values - their mean) x (shape - its mean)) / sum((shape - its mean)^2), and that last sum (with
    noise of standard deviation s in every pixel, the standard error of the height is s / sqrt(sum)). The height is
    None when the shape is flat over these pixels."""
    centred = shape - shape.mean()
    norm = float((centred * centred).sum())
    if not norm > 0.0:
        return None, 0.0
    return float(((values - values.mean()) * centred).sum() / norm), norm


def _height_scatter(frame, template):
    """How much a matched height really scatters in this frame. The height of the PSF template is read (as
    _matched_height does) on the windows of a tiling of the frame, one window beside the other from the top left
    corner; returned: their robust standard deviation, 1.4826 x the median distance from their median (the windows
    that hold a spot do not count), and sum((template - its mean)^2). Read this way the value also holds when the
    noise of neighbouring pixels is linked (a smoothed or enlarged video), where a noise read from the differences
    between neighbouring pixels is far too small. 0 when the frame holds fewer than 16 such windows."""
    w = template.shape[0]
    centred = (template - template.mean()).ravel()
    norm = float((centred * centred).sum())
    if frame.shape[0] < w or frame.shape[1] < w:
        return 0.0, norm
    windows = np.lib.stride_tricks.sliding_window_view(frame, (w, w))[::w, ::w].reshape(-1, w * w)
    if len(windows) < 16:
        return 0.0, norm
    heights = (windows - windows.mean(axis=1, keepdims=True)) @ centred / norm
    return 1.4826 * float(np.median(np.abs(heights - np.median(heights)))), norm


def _shadows_of_frame(frame, rows, cols, x_var, y_var, rho, amp, half, template, share, clear):
    """The spots of one frame that are shadows (True = shadow). See remove_shadows()."""
    height, width = frame.shape
    n = len(amp)
    shadow = np.zeros(n, dtype=bool)
    bright = amp >= 0
    valid = (x_var > 0) & (y_var > 0) & (amp != 0)
    width_of = np.sqrt(np.where(valid, np.maximum(x_var, y_var), 0.0))
    # the pixel a spot lies in: the nearest whole number, a half going up (written out: the same in the C++ version)
    centre_row = np.floor(rows + 0.5).astype(np.int64)
    centre_col = np.floor(cols + 0.5).astype(np.int64)
    row_a, row_b = np.maximum(0, centre_row - half), np.minimum(height, centre_row + half + 1)
    col_a, col_b = np.maximum(0, centre_col - half), np.minimum(width, centre_col + half + 1)
    # how far the Gaussian of a spot can be felt in the window of another one
    reach = half * np.sqrt(2.0) + 5.0 * width_of + 1.0

    # 1. the order: by the height of the PSF found in the frame at the place of each spot (what the detection saw)
    strength = np.zeros(n)
    for i in range(n):
        if row_a[i] < row_b[i] and col_a[i] < col_b[i]:
            part = template[row_a[i] - (centre_row[i] - half):row_b[i] - (centre_row[i] - half),
                            col_a[i] - (centre_col[i] - half):col_b[i] - (centre_col[i] - half)]
            found, _ = _matched_height(frame[row_a[i]:row_b[i], col_a[i]:col_b[i]], part)
            strength[i] = abs(found) if found is not None else 0.0
    order = np.argsort(-strength, kind='stable')

    # 2. from the strongest to the weakest: test, then subtract the spots that are kept
    left_over = frame.copy()                         # the frame minus the Gaussians of the spots kept so far
    kept = np.zeros(n, dtype=bool)
    scatter = None                                   # of a matched height in this frame: read when it is first needed
    for i in order:
        subtracted_height = amp[i]
        if valid[i] and row_a[i] < row_b[i] and col_a[i] < col_b[i]:
            near = kept & (bright != bright[i]) & (np.hypot(rows - rows[i], cols - cols[i]) <= reach)
            if near.any():
                own = _fitted_gaussian(np.arange(row_a[i], row_b[i], dtype=np.float64), np.arange(col_a[i], col_b[i], dtype=np.float64),
                                       rows[i], cols[i], x_var[i], y_var[i], rho[i])
                left, norm = _matched_height(left_over[row_a[i]:row_b[i], col_a[i]:col_b[i]], own)
                if left is not None and left / amp[i] < share:
                    # Less than `share` of the fitted amplitude is left. The spot is kept all the same when what is
                    # left of it stands clearly above the noise: its fitted amplitude was too large (the fit had the
                    # stronger spot in its window), but its own Gaussian is in the frame.
                    if scatter is None:
                        scatter, template_norm = _height_scatter(frame, template)
                    sign = 1.0 if amp[i] >= 0 else -1.0
                    # (the scatter is that of the PSF template: brought to the shape of this spot)
                    if scatter > 0.0 and left * sign >= clear * scatter * np.sqrt(template_norm / norm):
                        subtracted_height = left     # ... and it is subtracted with the height that is there
                    else:
                        shadow[i] = True
                        continue
        if valid[i]:
            box = int(np.ceil(5.0 * width_of[i])) + 1
            ra, rb = max(0, int(centre_row[i]) - box), min(height, int(centre_row[i]) + box + 1)
            ca, cb = max(0, int(centre_col[i]) - box), min(width, int(centre_col[i]) + box + 1)
            if ra < rb and ca < cb:
                left_over[ra:rb, ca:cb] -= subtracted_height * _fitted_gaussian(
                    np.arange(ra, rb, dtype=np.float64), np.arange(ca, cb, dtype=np.float64), rows[i], cols[i], x_var[i], y_var[i], rho[i])
            kept[i] = True
    return shadow


def remove_shadows(frames, coords, pdfs, infos, window_size, psf_sigma, share=SHADOW_SHARE, clear=SHADOW_CLEAR):
    """Takes out the shadows of the spots of an interferometric video.

    The detection compares each window with its own mean. Around a spot it therefore sees a weak spot of the OPPOSITE
    sign: the spot sits at the edge of the windows around it and lifts their mean. In an ordinary video these shadows
    are dark and are never looked for; here the other sweep finds them. Two or three spots of the same sign close
    together add their shadows, and the shadow of a spot wider than the PSF lies farther out.

    The rule, frame by frame (only frames that hold spots of both signs):
      1. The spots are gone through from the strongest to the weakest. 'Strongest' = the height of the PSF found in
         the frame at the place of the spot (what the detection saw), not the fitted amplitude: the fit of a shadow
         can give a large amplitude that is not in the frame.
      2. A spot that has a stronger KEPT spot of the OTHER sign near it is tested: the Gaussians of all the spots
         kept so far are subtracted from the frame, and what is left is matched with the spot's own fitted Gaussian
         on the window around it (least squares, with a constant level). A real spot keeps its own Gaussian in the
         frame; a shadow has nothing of its own. The spot is kept when
           - at least `share` (half) of its fitted amplitude is left, or
           - what is left stands clearly above the noise: at least `clear` (12) standard errors of that height. The
             standard error is read from the frame itself (how much the height of the PSF scatters over the windows
             of a tiling of the frame), so it also holds for smoothed or enlarged videos. This is for a spot whose
             fit had the stronger spot in its window and gave an amplitude several times too large.
         Otherwise it is a shadow and is taken out.
      3. A spot that is kept is subtracted for the tests of the weaker ones (with its fitted amplitude; with the
         height that was left when it was kept by the second condition). A spot that is taken out is not.
    A spot with no stronger kept spot of the other sign near it is never tested: it stays.

    Known limits (measured on simulated frames, see the report of the 1.6.4 update):
      - a real spot that lies on the shadow of a much stronger spot of the other sign (about 4 to 6 PSF widths from
        it) is taken out with the shadow when it is both weaker than the shadow and below the 12 standard errors;
      - two strong spots of opposite sign closer than about 5 PSF widths are fitted badly, and a false spot can stay
        beside them;
      - a shadow is taken out only when what casts it was itself localized. Shadows of things that are not localized
        stay: a single very bright or very dark pixel (100 noise sd or more), a spot cut by the frame edge that the
        detection missed, edges and steep steps of the background.

    frames: the frames as they are (scaled to 0..1, not flipped); coords, pdfs, infos: per frame, bright spots first,
    the dark ones already through dark_spots_to_original(). Returns coords, pdfs, infos without the shadows, and the
    number of spots taken out."""
    half = int(window_size) // 2
    grid = np.arange(-half, half + 1, dtype=np.float64)
    template = np.exp(-(grid[:, None] ** 2 + grid[None, :] ** 2) / (2.0 * float(psf_sigma) ** 2))
    kept_coords, kept_pdfs, kept_infos, removed = [], [], [], 0
    for f, (frame_coords, frame_pdfs, frame_infos) in enumerate(zip(coords, pdfs, infos)):
        shadow = None
        if len(frame_coords) > 1:
            amp = np.array([v[3] for v in frame_infos], dtype=np.float64)
            if (amp >= 0).any() and (amp < 0).any():
                shadow = _shadows_of_frame(np.asarray(frames[f], dtype=np.float64),
                                           np.array([c[0] for c in frame_coords], dtype=np.float64),
                                           np.array([c[1] for c in frame_coords], dtype=np.float64),
                                           np.array([v[0] for v in frame_infos], dtype=np.float64),
                                           np.array([v[1] for v in frame_infos], dtype=np.float64),
                                           np.array([v[2] for v in frame_infos], dtype=np.float64),
                                           amp, half, template, share, clear)
        if shadow is None or not shadow.any():
            kept_coords.append(list(frame_coords))
            kept_pdfs.append(list(frame_pdfs))
            kept_infos.append(list(frame_infos))
            continue
        removed += int(shadow.sum())
        kept_coords.append([v for v, gone in zip(frame_coords, shadow) if not gone])
        kept_pdfs.append([v for v, gone in zip(frame_pdfs, shadow) if not gone])
        kept_infos.append([v for v, gone in zip(frame_infos, shadow) if not gone])
    return kept_coords, kept_pdfs, kept_infos, removed


def _threshold_z(threshold, window_pixels):
    """The z that a detection threshold stands for: the detection takes a window when
    (n / 2) log(1 + z^2 / (n DETECTION_SCALE)) is above the threshold (noise_map), n = pixels of the window."""
    n = float(window_pixels)
    return float(np.sqrt(n * noise_map.DETECTION_SCALE * (np.exp(2.0 * float(threshold) / n) - 1.0)))


def _pixel_noise(frame):
    """Robust standard deviation of the noise of one pixel of a frame, from the differences between neighbouring
    pixels (down and across together): 1.4826 x their median size / sqrt(2). Spots and a slowly changing background
    do not count. Too small when the noise of neighbouring pixels is linked."""
    sizes = np.concatenate([np.abs(np.diff(frame, axis=0)).ravel(), np.abs(np.diff(frame, axis=1)).ravel()])
    if sizes.size < 1:
        return 0.0
    return 1.4826 * float(np.median(sizes)) / np.sqrt(2.0)


def _fails_median_check(frame, rows, cols, amp, half, template, threshold_z, share):
    """The spots of one frame that do not pass the median check (True = taken out). See median_check()."""
    height, width = frame.shape
    n = len(amp)
    gone = np.zeros(n, dtype=bool)
    # the standard error of a height of the PSF in this frame: the smaller of the two readings; a reading of 0 is no
    # reading (too few windows for the scatter; for the pixel noise, a frame of whole numbers with little noise,
    # where more than half of the neighbouring pixels are equal) and the other one is used alone
    scatter, template_norm = _height_scatter(frame, template)
    from_pixels = _pixel_noise(frame) / np.sqrt(template_norm) if template_norm > 0.0 else 0.0
    if scatter > 0.0 and from_pixels > 0.0:
        error = min(scatter, from_pixels)
    else:
        error = max(scatter, from_pixels)
    if not error > 0.0:
        return gone                                  # a frame without noise: nothing to compare with
    limit = share * threshold_z * error
    # the pixel a spot lies in: the nearest whole number, a half going up (as in _shadows_of_frame)
    centre_row = np.floor(rows + 0.5).astype(np.int64)
    centre_col = np.floor(cols + 0.5).astype(np.int64)
    box = 2 * half
    for i in range(n):
        r0, c0 = int(centre_row[i]), int(centre_col[i])
        ra, rb = max(0, r0 - half), min(height, r0 + half + 1)
        ca, cb = max(0, c0 - half), min(width, c0 + half + 1)
        if ra >= rb or ca >= cb:
            continue
        part = template[ra - (r0 - half):rb - (r0 - half), ca - (c0 - half):cb - (c0 - half)]
        base = float(np.median(frame[max(0, r0 - box):min(height, r0 + box + 1), max(0, c0 - box):min(width, c0 + box + 1)]))
        found = float(((frame[ra:rb, ca:cb] - base) * part).sum() / (part * part).sum())
        sign = 1.0 if amp[i] >= 0 else -1.0
        if found * sign < limit:
            gone[i] = True
    return gone


def median_check(frames, coords, pdfs, infos, window_size, psf_sigma, threshold, share=MEDIAN_SHARE):
    """Takes out the spots of an interferometric video that have nothing of their own in the frame.

    The detection compares each window with its own MEAN. Something of the other sign at the edge of the window (a
    spot, a step or a slope of the background) moves that mean, and the middle of the window then looks like a spot
    although nothing is there. remove_shadows() takes such a spot out when what causes it was itself localized; this
    check needs no neighbour. It asks every spot again, with a base that such a thing does not move: the MEDIAN of
    the pixels around it.

    Per spot: the height of the PSF at the place of the spot, read in the frame against the median of a box of
    twice the window (side 4 x half + 1 px) as the base:
        height = sum((window - median of the box) x PSF) / sum(PSF^2), in the sign of the spot.
    The spot is kept when this height is at least `share` (half) of the weakest height the detection takes at the
    threshold of the run: (z of the threshold) x (standard error of a height of the PSF in this frame). The standard
    error is read from the frame in two ways and the smaller is used: the scatter of the height of the PSF over a
    tiling of the frame (_height_scatter: right when the noise of neighbouring pixels is linked, too large when the
    frame is crowded with strong spots), and the noise of neighbouring pixels / sqrt(sum((PSF - its mean)^2))
    (_pixel_noise: right in a crowded frame, too small with linked noise). When one of the two reads 0 the other is
    used alone. A spot seen by the detection only because its window mean was moved has a height near zero here; a
    real spot keeps about its own height.

    Every spot of every frame is asked, after remove_shadows(). A frame without noise is left as it is.

    Known limits (measured on simulated frames, see the report of the 1.6.4 update):
      - a real weak spot that sits on a wide structure of the other sign (several PSF widths wide) can be taken out;
      - a false spot that has light of its own stays: a second localization of a real spot, a detection of noise;
      - in the middle of several strong spots of one sign that fill most of the box, the median itself is moved.

    frames: the frames as they are (scaled to 0..1, not flipped); coords, pdfs, infos: per frame, the dark spots
    already through dark_spots_to_original(). Returns coords, pdfs, infos without the spots taken out, and their
    number."""
    half = int(window_size) // 2
    grid = np.arange(-half, half + 1, dtype=np.float64)
    template = np.exp(-(grid[:, None] ** 2 + grid[None, :] ** 2) / (2.0 * float(psf_sigma) ** 2))
    threshold_z = _threshold_z(threshold, template.size)
    kept_coords, kept_pdfs, kept_infos, removed = [], [], [], 0
    for f, (frame_coords, frame_pdfs, frame_infos) in enumerate(zip(coords, pdfs, infos)):
        gone = None
        if len(frame_coords) > 0:
            gone = _fails_median_check(np.asarray(frames[f], dtype=np.float64),
                                       np.array([c[0] for c in frame_coords], dtype=np.float64),
                                       np.array([c[1] for c in frame_coords], dtype=np.float64),
                                       np.array([v[3] for v in frame_infos], dtype=np.float64),
                                       half, template, threshold_z, share)
        if gone is None or not gone.any():
            kept_coords.append(list(frame_coords))
            kept_pdfs.append(list(frame_pdfs))
            kept_infos.append(list(frame_infos))
            continue
        removed += int(gone.sum())
        kept_coords.append([v for v, out in zip(frame_coords, gone) if not out])
        kept_pdfs.append([v for v, out in zip(frame_pdfs, gone) if not out])
        kept_infos.append([v for v, out in zip(frame_infos, gone) if not out])
    return kept_coords, kept_pdfs, kept_infos, removed


def merge_two_sided(bright, dark, frames, window_size, psf_sigma, threshold):
    """The spots of the two sweeps of an interferometric video in one list per frame (bright ones first), after the
    two post-processing steps: remove_shadows(), then median_check(). bright, dark: (coords, pdfs, infos) of each
    sweep, the dark ones already through dark_spots_to_original(); frames: the frames as they are; threshold: the
    detection threshold of the run. Returns coords, pdfs, infos, the number of shadows taken out and the number of
    spots taken out by the median check."""
    if not (len(bright[0]) == len(dark[0]) == len(frames)):
        raise ValueError(f'the two sweeps do not cover the same frames ({len(bright[0])}, {len(dark[0])} of {len(frames)})')
    coords = [list(a) + list(b) for a, b in zip(bright[0], dark[0])]
    pdfs = [list(a) + list(b) for a, b in zip(bright[1], dark[1])]
    infos = [list(a) + list(b) for a, b in zip(bright[2], dark[2])]
    coords, pdfs, infos, nb_shadows = remove_shadows(frames, coords, pdfs, infos, window_size, psf_sigma)
    coords, pdfs, infos, nb_unsupported = median_check(frames, coords, pdfs, infos, window_size, psf_sigma, threshold)
    return coords, pdfs, infos, nb_shadows, nb_unsupported


LAST_MESSAGE = ''   # why the last run_process() did not finish ('' when it did)


def _is_memory_error(error):
    """True for the errors that mean 'out of memory', in the RAM or on the graphics card."""
    if isinstance(error, MemoryError):
        return True
    text = f'{type(error).__name__} {error}'.lower()
    return any(word in text for word in ('outofmemory', 'out of memory', 'out_of_memory', 'alloc_failed', 'bad_alloc',
                                         'cannot allocate memory'))


def _release_memory():
    gc.collect()
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def run(input_video_path:str, output_path:str, window_size=None, threshold=1.0, deflation=0, sigma=4.0, shift=1, z_calib=None,
        gpu_on=True, save_video=False, verbose=False, batch=False, realtime_visualization=False, return_state=0, batch_size=0,
        psf_sigma=None, return_message=None):

    global VERBOSE
    global BATCH
    global MEM_SIZE 
    global WINSIZE 
    global THRES_ALPHA 
    global DEFLATION_LOOP_IN_BACKWARD
    global CUDA
    global P0 
    global GAUSS_SEIDEL_DECOMP
    global CORE 
    global PARALLEL
    global PBAR
    global BINARY_THRESHOLDS
    global MULTI_THRESHOLDS
    global gpu_module
    global BLANK_FRAMES


    def fail(text):
        # A run that cannot go on: the reason is shown, and handed to run_process() when it started this run.
        memory.warn(text)
        if return_message is not None:
            try:
                return_message.value = text.encode('utf-8', 'replace')[:len(return_message) - 1]
            except Exception:
                pass
        return False

    loc_output_path = f'{output_path}/{video_base_name(input_video_path)}'
    # The user gives the PSF width (1 standard deviation, in pixels); the sliding window is set from it.
    # If only window_size is given, the PSF width follows the window as before ((window_size // 2) / 2).
    if psf_sigma is None and window_size is None:
        psf_sigma = DEFAULT_PSF_SIGMA
    if psf_sigma is not None:
        if not valid_psf_sigma(psf_sigma):
            print(PSF_SIGMA_ERROR.format(psf_sigma))
            return False
        window_size = window_from_psf_sigma(psf_sigma)
    WINSIZE = window_size
    THRES_ALPHA = threshold
    DEFLATION_LOOP_IN_BACKWARD = deflation  # DEPRECATED (deflation): keep 0. See the note above subtract_pdf().
    VERBOSE = verbose
    BATCH = batch
    P0 = [1.5, 0., 1.5, 0., 0., 0.5]
    GAUSS_SEIDEL_DECOMP = 1
    CORE = 4
    PARALLEL = False
    BINARY_THRESHOLDS = None
    MULTI_THRESHOLDS = None


    # The linear-algebra library takes its working buffers the first time it is used. Use it once now, while the
    # memory is free: when it cannot get them later, in the middle of a batch, it does not report an error.
    _warm = np.ones((512, 64), dtype=np.float32) @ np.ones((64, 64), dtype=np.float32)
    _warm = np.ones((512, 64), dtype=np.float32) @ np.ones(64, dtype=np.float32)
    del _warm

    # The whole video is read into the RAM: stop here, with the reason, when it cannot fit.
    video = memory.video_shape(input_video_path)
    free_ram = memory.available_ram()
    too_large = memory.cannot_read(video, free_ram)
    if not memory.video_fits(video, free_ram):
        return fail(too_large)
    try:
        images, s_min_raw, frame_max_raw = read_tif(input_video_path, return_params=True)
    except MemoryError:
        return fail(too_large)
    except UnreadableVideo as error:
        return fail(str(error))
    blank_frames_message()      # the count of blank frames starts at 0 for this run
    interferometric = is_interferometric(s_min_raw)
    if interferometric:
        memory.warn('This video holds negative values: it is taken as an interferometric video. Bright and dark spots '
                    'are localized: the localization runs twice, on the frames as they are and on the frames with '
                    'their sign flipped.')
        if realtime_visualization:
            memory.warn('The real-time view shows the bright spots as they are found in the first of the two sweeps: no '
                        'dark spot, and before the shadows are taken out. The result files hold the final list.')
    CUDA, _ = initialization(gpu_on, ptype=0, verbose=VERBOSE, batch=BATCH)
    if CUDA:
        from FreeTrace.module import gpu_module
        MEM_SIZE = gpu_module.get_gpu_mem_size()

    def usual_batch(on_card):
        # The number of frames per step when the memory is not short (unchanged from earlier versions).
        if batch_size > 0:
            return batch_size
        if on_card:
            return max(1, int(64 * 512 * 512 / images.shape[1] / images.shape[2] * (7**2 / WINSIZE**2) * MEM_SIZE / 24 * shift**2))
        return max(1, min(50, int(2.7 * 4194304 / images.shape[1] / images.shape[2] * (7**2 / WINSIZE**2))))

    DIV_Q = usual_batch(CUDA)
    if WINSIZE % 2 == 0:
        WINSIZE += 1

    # No more frames at once than the free memory holds (RAM, and the graphics card when it is used).
    fit, ram_need, ram_free, card_need, card_free = memory.frames_that_fit(images.shape[1], images.shape[2], WINSIZE, shift, gpu=CUDA)
    if CUDA and fit is not None and fit < 1 and card_free is not None and memory.SAFETY * card_free < card_need:
        card_need_text, card_free_text = memory.two_sizes(card_need / memory.SAFETY, card_free)
        memory.warn(f'Not enough graphics-card memory to localize one frame of {images.shape[1]} x {images.shape[2]} pixels with a '
                    f'{WINSIZE} x {WINSIZE} window (about {card_need_text} of free memory needed on the card, '
                    f'{card_free_text} free): the localization runs on the CPU instead.')
        CUDA = False
        DIV_Q = usual_batch(False)
        fit, ram_need, ram_free, card_need, card_free = memory.frames_that_fit(images.shape[1], images.shape[2], WINSIZE, shift, gpu=False)
    no_room = memory.cannot_localize(images.shape[1], images.shape[2], WINSIZE, ram_need, ram_free)
    if fit is not None:
        if fit < 1:
            return fail(no_room)
        if DIV_Q > fit:
            if batch_size > 0:
                memory.warn(f'{batch_size} frames per step do not fit in the free memory: {fit} frame(s) per step are used.')
            DIV_Q = fit

    dim = 2
    xyz_coords = []
    reg_pdfs = []
    reg_infos = []
    SINGLE_WINSIZES, SINGLE_RADIUS, MULTI_WINSIZES, MULTI_RADIUS = params_gen(WINSIZE, psf_sigma)
    forward_gauss_grids = gauss_psf(SINGLE_WINSIZES,SINGLE_RADIUS)
    backward_gauss_grids = gauss_psf(MULTI_WINSIZES, MULTI_RADIUS)


    realtime_obj = None
    if realtime_visualization:
        from FreeTrace.module.image_module import RealTimePlot
        realtime_obj = RealTimePlot(f'Localization : {input_video_path}', show_frame=True)
        realtime_obj.turn_on()


    np.random.seed(42)  # Modified by Claude (claude-opus-4-6, Anthropic AI) - 2026-03-14
    if VERBOSE:
        PBAR = tqdm(total=len(images) * (2 if interferometric else 1), desc="Localization", unit=f"frame", ncols=120)
    if PARALLEL:
        for div_q in range(0, len(images), CORE * DIV_Q):
            with concurrent.futures.ProcessPoolExecutor() as executor:
                executors = {i: None for i in range(CORE)}
                for cc in range(CORE):
                    if div_q + cc*DIV_Q < len(images):
                        future = executor.submit(main_process, images[div_q + cc*DIV_Q: div_q + cc*DIV_Q + DIV_Q],
                                                 forward_gauss_grids, backward_gauss_grids,
                                                 SINGLE_WINSIZES, SINGLE_RADIUS, BINARY_THRESHOLDS,
                                                 MULTI_WINSIZES, MULTI_RADIUS, MULTI_THRESHOLDS,
                                                 P0, shift, GAUSS_SEIDEL_DECOMP, THRES_ALPHA, DEFLATION_LOOP_IN_BACKWARD)
                        executors[cc] = future
                for wait_ in executors:
                    if type(executors[wait_]) is concurrent.futures.Future:
                        xyz_coord, pdf, info = executors[wait_].result()
                        xyz_coords.extend(xyz_coord)
                        reg_pdfs.extend(pdf)
                        reg_infos.extend(info)
    else:
        def say(text):
            # a message during the steps: on a line of its own, not glued to the progress bar
            memory.warn(('\n' if VERBOSE else '') + text)

        # An ordinary video goes through the detection and the fit once. An interferometric video goes through them
        # twice: as it is (bright spots) and with the sign of its frames flipped (dark spots).
        sweeps = (False, True) if interferometric else (False,)
        found = []
        for dark in sweeps:
            np.random.seed(42)                # every sweep starts from the same padding noise
            xyz_coords, reg_pdfs, reg_infos = [], [], []
            blank_at_start = BLANK_FRAMES
            div_q = 0
            while div_q < len(images):
                out_of_memory = False
                blank_before = BLANK_FRAMES
                frames = images[div_q:div_q+DIV_Q]
                if dark:
                    frames = flipped(frames)
                try:
                    xyz_coord, pdf, info = main_process(frames, forward_gauss_grids, backward_gauss_grids,
                                                       SINGLE_WINSIZES, SINGLE_RADIUS, BINARY_THRESHOLDS,
                                                       MULTI_WINSIZES, MULTI_RADIUS, MULTI_THRESHOLDS,
                                                       P0, shift, GAUSS_SEIDEL_DECOMP, THRES_ALPHA, DEFLATION_LOOP_IN_BACKWARD)
                except Exception as error:
                    if not _is_memory_error(error):
                        raise
                    out_of_memory = True
                del frames
                if out_of_memory:
                    # The memory ran out although the estimate said it would hold: half the frames of this step, then the
                    # CPU, and only then give up. (Here, after the 'except' block: only now are the arrays of the failed
                    # step free to be given back.)
                    _release_memory()
                    BLANK_FRAMES = blank_before         # the frames of this step are counted when the step is done again
                    tried = len(images[div_q:div_q+DIV_Q])
                    if tried > 1:
                        DIV_Q = max(1, tried // 2)
                        say(f'Not enough memory for {tried} frames at once: going on with {DIV_Q} frame(s) per step.')
                        continue
                    if CUDA:
                        CUDA = False
                        DIV_Q = usual_batch(False)
                        fit = memory.frames_that_fit(images.shape[1], images.shape[2], WINSIZE, shift, gpu=False)[0]
                        if fit is not None:
                            DIV_Q = max(1, min(DIV_Q, fit))
                        say(f'Not enough memory for one frame with the graphics card: going on with the CPU, {DIV_Q} frame(s) per step.')
                        continue
                    if VERBOSE:
                        PBAR.close()
                    return fail(memory.ran_out(images.shape[1], images.shape[2], WINSIZE))
                # Coord date is stored as y, x, z
                xyz_coords.extend(xyz_coord)
                reg_pdfs.extend(pdf)
                reg_infos.extend(info)
                if realtime_visualization and not dark:
                    realtime_obj.put_into_queue((images[div_q:div_q+DIV_Q], xyz_coord, div_q), mod_n=2) 

                if VERBOSE:
                    PBAR.update(len(images[div_q:div_q+DIV_Q]))
                div_q += DIV_Q
            if dark:
                reg_infos = dark_spots_to_original(reg_infos)
                BLANK_FRAMES = blank_at_start     # a blank frame is counted once, not once per sweep
            found.append((xyz_coords, reg_pdfs, reg_infos))

        xyz_coords, reg_pdfs, reg_infos = found[0]
        if interferometric:
            nb_bright = sum(len(c) for c in found[0][0])
            nb_dark = sum(len(c) for c in found[1][0])
            xyz_coords, reg_pdfs, reg_infos, nb_shadows, nb_unsupported = merge_two_sided(
                found[0], found[1], images, SINGLE_WINSIZES[0][0], SINGLE_RADIUS[0], THRES_ALPHA)
            say(f'Interferometric video: {nb_bright} bright and {nb_dark} dark spots found; {nb_shadows} of them taken out as '
                f'shadows of stronger spots of the other sign, {nb_unsupported} by the median check.')
        del found

    if VERBOSE:
        PBAR.close()

    #reg_pdfs, xyz_coords, reg_infos = intensity_distribution(images, reg_pdfs, xyz_coords, reg_infos, sigma=sigma)
    if z_calib is not None:
        dim = 3
        xyz_coords = calibration_3d(xyz_coords, reg_infos, z_calib)

    blank = blank_frames_message()
    if blank:
        memory.warn(blank)
    if realtime_obj is not None:
        realtime_obj.turn_off()

    # Compute per-spot local background statistics from the residual frame,
    # de-normalised to raw ADU. Pure additive — does not modify xyz_coords/reg_pdfs/reg_infos.
    try:
        bg_stats = compute_background_stats(images, xyz_coords, reg_pdfs, reg_infos,
                                            s_min_raw, frame_max_raw)
    except MemoryError:
        # three optional columns: the localization itself is complete and is written without them
        bg_stats = None
        memory.warn('Not enough memory (RAM) for the background values of the spots: the columns bg_median, bg_var and '
                    'integrated_flux are written as nan. The localization itself is complete.')
    write_localization(loc_output_path, xyz_coords, reg_pdfs, reg_infos, bg_stats=bg_stats,
                       s_min=s_min_raw, frame_max_raw=frame_max_raw)
    if return_state != 0:
        return_state.value = 1          # the localizations are written: the run has succeeded
    # The video of the localizations comes after the file: it needs much memory, and must not cost the localization.
    if save_video:
        video_need = memory.loc_video_need(images.size)
        video_free = memory.available_ram()
        if video_free is not None and video_need > memory.SAFETY * video_free:
            memory.warn(f'The video of the localizations was not written: it needs about '
                        f'{memory.need_and_free(video_need / memory.SAFETY, video_free)} (RAM). '
                        'The localization itself is complete.')
        else:
            print(f'Visualizing localizations...')
            try:
                visualilzation(loc_output_path, images, xyz_coords)
            except MemoryError:
                memory.warn('The video of the localizations was not written: not enough memory (RAM). '
                            'The localization itself is complete.')
            except Exception as error:
                memory.warn(f'The video of the localizations was not written ({type(error).__name__}: {error}). '
                            'The localization itself is complete.')
    try:
        make_loc_depth_image(loc_output_path, xyz_coords, multiplier=4, winsize=WINSIZE, resolution=2, dim=dim)
    except MemoryError:
        memory.warn('The density image was not drawn: not enough memory (RAM). The localization itself is complete.')

    return True


def run_process(input_video_path:str, output_path:str, window_size=None, threshold=1.0, deflation=0, sigma=4.0, shift=1, z_calib=None,
                gpu_on=True, save_video=False, verbose=False, batch=False, realtime_visualization=False, batch_size=0,
                psf_sigma=None) -> bool:
    """
    Create a process to localize the positions of particles from video.

    @params
        input_video_path:
        Path of input video. Currently we only accept .tiff format. (video.tiff)

        output_path:
        Path to save the output files. (video_loc.csv and supplementary outputs depending on the visualization options will be saved in this path)
        
        psf_sigma (pixel):
        Width of the PSF: standard deviation (1 sigma) of a spot at pixel scale. The sliding window to search the signals of particles
        is set from it, so that it contains the PSF (2 * ceil(3 * psf_sigma) + 1 pixels). Default is 1.0 if neither psf_sigma nor window_size is given.

        window_size (pixel):
        Sliding window length at pixel scale. Only used when psf_sigma is not given: the PSF width then follows the window, (window_size // 2) / 2, as in earlier versions.
        
        threshold:
        Detection threshold: how far above the noise of the image a particle must be, inside a sliding window, to be kept. The noise is measured from each frame, in blocks. At 1.0 the fitted height of the particle is about 6 times its standard error (for a PSF width of 1.0, a peak of 4 to 5 times the noise of one pixel; for 2.0, about 2 times); a low value increases the detection rate, less sure particles included (around 0.5 noise starts to pass); a high value keeps only the surer ones (2.0: about 9 times). Values used with versions before 1.6.4 do not mean the same.
        
        deflation:
        Deflation loop to search particles iteratively. (deprecated)
        
        sigma:
        Standard deviation to detect the overlapped particles. (deprecated)
        
        shift:
        Value of pixel to shift the sliding window for the detction of particles.

        z_calib:
        Write y_variance - x_varince on z coordinates. (developping)
        
        gpu_on:
        Accelerate the computation of localization using GPU.
        
        save_video:
        Save a video of localized particle result.
        
        verbose:
        Print the progress.
        
        realtime_visualization:
        Real time visualization of progress.

    @return
        return:
        It returns True if the localization of particles is finished succesfully, False otherwise.
        The unit of saved particle coordinates are pixel.
    """
    
    global LAST_MESSAGE
    from multiprocessing import Process, Value, Array
    return_state = Value('b', 0)
    return_message = Array('c', 1000)
    options = {
        'window_size': window_size,
        'threshold': threshold,
        'deflation': deflation,
        'sigma': sigma,
        'shift': shift,
        'z_calib': z_calib,
        'gpu_on': gpu_on,
        'save_video': save_video,
        'verbose': verbose,
        'batch': batch,
        'realtime_visualization': realtime_visualization,
        'return_state': return_state,
        'batch_size': batch_size,
        'psf_sigma': psf_sigma,
        'return_message': return_message
    }

    p = Process(target=run, args=(input_video_path, output_path),  kwargs=options)
    exit_code = None
    try:
        p.start()
        p.join()
        exit_code = p.exitcode
    except KeyboardInterrupt:
        print("Caught KeyboardInterrupt, terminating childs")
        p.terminate()
        p.join()
    finally:
        p.close()
    # Why the run did not finish, for the caller (the GUI shows it): the reason the run gave itself, or what the
    # way it ended says (a run that the system kills gives no reason of its own).
    LAST_MESSAGE = ''
    if not return_state.value:
        LAST_MESSAGE = return_message.value.decode('utf-8', 'replace')
        if not LAST_MESSAGE and exit_code is not None and exit_code != 0:
            if exit_code == -9:
                LAST_MESSAGE = ('The localization was stopped by the system (signal 9). The usual cause is that the memory '
                                '(RAM) ran out: close other programs, or use a smaller PSF width, or a shorter or cropped video.')
            elif exit_code < 0:
                LAST_MESSAGE = f'The localization stopped unexpectedly (signal {-exit_code}): see the messages above.'
            else:
                LAST_MESSAGE = f'The localization stopped with an error (exit code {exit_code}): see the messages above.'
            memory.warn(LAST_MESSAGE)
    elif exit_code is not None and exit_code != 0:
        # The localization file is written (the run counts as done), but the process did not end well afterwards.
        how = f'signal {-exit_code}' if exit_code < 0 else f'exit code {exit_code}'
        memory.warn(f'The localization is complete and written, but the process ended ({how}) while the video of the '
                    'localizations or the density image was made: they may be missing.'
                    + (' The usual cause is that the memory (RAM) ran out.' if exit_code == -9 else ''))
    return return_state.value
