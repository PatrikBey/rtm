#########################################################################
#                                      ###     ###    #######   ###     #
#                                      ###     ###   ###        ###     #
#                                      ###     ###   ###        ###     #
#                                      ###     ###   ###        ###     #
#                                       #########     #######   #########
#                                                                       #
#                                                                       #
#                GRAPH REPRESENTATION OF INTELLIGENCE                   #
#                                                                       #
# The following script generates figures of the current project.        #
#                                                                       #
# Generated figures include:                                            #
# * 1. lesion distribution                                              #
# * 2. reaction-time distributions / vs lesion volume                   #
# * 3. graph-layers (co-occurrence & behaviours)                        #
# * 4. joint fitted layer                                               #
# * 5. mapping of z-scores for tasks                                    #
# * 6. mapping of z-scores for validation                               #
# * 7. validation substrate mappings                                    #
#                                                                       #
#                                                                       #
# authors: Bey, Patrik                                                  #
#                                                                       #
# last update: 2026/09/16                                               #
#                                                                       #
#                                                                       #
#########################################################################


#################################
#      prepare environment      #
#################################

import numpy as np, nilearn.plotting, matplotlib.pyplot as plt, nibabel
from matplotlib.colors import LinearSegmentedColormap



#################################
#      prepare global variables      #
#################################

# UCL200 colours
bright_colour = '#30d6ff'
dark_colour = '#361a54'
mig_colour = '#ba82ff'

pale2blue = ['#eedeff','#ddbdff','#ba82ff','#30d6ff']
pale2bluecmap = LinearSegmentedColormap.from_list('pale2blue', pale2blue)

purp2blue = [dark_colour, '#30d6ff']
purp2bluecmap = LinearSegmentedColormap.from_list('purp2blue', purp2blue)

# base colourmaps
cmap = 'gnuplot2'

part = np.genfromtxt('/data/patrik/RT/RTM/participants.tsv', dtype=str, delimiter='\t')
features = part[0,:].astype(str).tolist()

MNI = nibabel.load('/data/patrik/RT/RTM/mni152.nii.gz')

#######################################################################
#               1. Lesion distribution mask
#######################################################################



AGGREGATE = nibabel.load('/data/patrik/RT/RTM/LesionAggregate_foreperiod_gonogo.nii.gz')


# AGGREGATE = nibabel.load('/data/patrik/hypolesion/rerun/final_test/lesion_aggregate.nii')
# MNI = nibabel.load('/data/patrik/hypolesion/rerun/final_test/mni_masked.nii.gz')

# nilearn.plotting.plot_stat_map    (AGGREGATE, title='Lesion Distribution Mask', display_mode='ortho', cut_coords=(0, 0, 0), alpha = .75)


# --- 8 axial slices: filled contours of AGGREGATE on the MNI template ---
agg_data = AGGREGATE.get_fdata()
agg_aff = AGGREGATE.affine
n_slices = 10
# voxel index -> world (mm) coordinates along each axis (axis-aligned MNI affine)
x_mm = agg_aff[0, 0] * np.arange(agg_data.shape[0]) + agg_aff[0, 3]
y_mm = agg_aff[1, 1] * np.arange(agg_data.shape[1]) + agg_aff[1, 3]
z_mm = agg_aff[2, 2] * np.arange(agg_data.shape[2]) + agg_aff[2, 3]

# MNI template coordinates (may differ in resolution from AGGREGATE)
mni_data = MNI.get_fdata()
mni_aff = MNI.affine
mni_x = mni_aff[0, 0] * np.arange(mni_data.shape[0]) + mni_aff[0, 3]
mni_y = mni_aff[1, 1] * np.arange(mni_data.shape[1]) + mni_aff[1, 3]
mni_z = mni_aff[2, 2] * np.arange(mni_data.shape[2]) + mni_aff[2, 3]
MX, MY = np.meshgrid(mni_x, mni_y, indexing='ij')

# n_slices evenly spaced slices across the MNI brain mask, with the outermost
# slices inset by `z_margin` (MNI) slices from the first/last non-zero MNI slice
z_margin = 25
mni_occupied = np.where((mni_data > 0).sum(axis=(0, 1)) > 0)[0]
mni_slices = np.linspace(mni_occupied.min() + z_margin, mni_occupied.max() - z_margin, n_slices).round().astype(int)
# matching AGGREGATE slice (closest in mm) for each MNI slice
z_slices = np.array([np.argmin(np.abs(z_mm - mni_z[k_mni])) for k_mni in mni_slices])

# shared contour levels across all slices (zeros stay transparent)
agg_levels = np.linspace(agg_data[agg_data > 0].min(), agg_data.max(), 10)
X, Y = np.meshgrid(x_mm, y_mm, indexing='ij')

fig, axs = plt.subplots(2, n_slices // 2, figsize=(n_slices * 2, 8), facecolor='white')
for ax, k_mni, k in zip(axs.ravel(), mni_slices, z_slices):
    # zeros in the MNI slice masked -> white background
    mni_slice = np.ma.masked_less_equal(mni_data[:, :, k_mni], 0)
    ax.set_facecolor('white')
    ax.pcolormesh(MX, MY, mni_slice, cmap='Greys_r', shading='auto', rasterized=True)
    slice_vals = np.ma.masked_less_equal(agg_data[:, :, k], 0)
    cf = ax.contourf(X, Y, slice_vals, levels=agg_levels, cmap=cmap, alpha=.5, zorder=10)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.invert_xaxis()  # radiological convention: R on the left, L on the right
    ax.set_title(f'z = {z_mm[k]:.0f} mm')
    ax.text(0, 1.01, 'R', transform=ax.transAxes, ha='left', va='bottom', fontsize=plt.rcParams['axes.titlesize'])
    ax.text(1, 1.01, 'L', transform=ax.transAxes, ha='right', va='bottom', fontsize=plt.rcParams['axes.titlesize'])

cax = fig.add_axes([0.92, 0.25, 0.012, 0.5])
fig.colorbar(cf, cax=cax, label='lesion count')
fig.suptitle('Lesion Distribution – axial slices')

plt.show()




#######################################################################
#               2. reaction-time vs lesion volume
#######################################################################

# x = part[1:,features.index('lesion_volume_mm3')]
# y_gonogo = part[1:,features.index('gonogo_median_rt')]
# y_foreperiod = part[1:,features.index('foreperiod_median_rt')]

# x_gonogo, vals_gonogo, x_foreperiod, vals_foreperiod = [], [], [], []

# for i in range(len(x)):
#     if y_gonogo[i] == '' or y_foreperiod[i] == '' or x[i] == '':
#         continue
#     else:
#         tmp_x = float(x[i])
#         tmp_gonogo = float(y_gonogo[i])
#         tmp_foreperiod = float(y_foreperiod[i])
#         plt.scatter(tmp_x, tmp_gonogo, color=bright_colour, label='Go/No-go' if i == 1 else "")
#         plt.scatter(tmp_x, tmp_foreperiod, color=dark_colour, label='Foreperiod long' if i == 1 else "")
#         x_gonogo.append(tmp_x)  
#         vals_gonogo.append(tmp_gonogo)
#         x_foreperiod.append(tmp_x)
#         vals_foreperiod.append(tmp_foreperiod)

# for tmp_x, tmp_y, colour in [(x_gonogo, vals_gonogo, bright_colour), (x_foreperiod, vals_foreperiod, dark_colour)]:
#     slope, intercept = np.polyfit(tmp_x, tmp_y, 1)
#     fit_x = np.array([min(tmp_x), max(tmp_x)])
#     plt.plot(fit_x, slope * fit_x + intercept, color=colour, linewidth=2)

# plt.legend()
# plt.xlabel(f'Lesion Volume (mm³)')
# plt.ylabel(f'Reaction Time (ms)')
# # plt.ylabel(f'Reaction Time (ms)')
# plt.suptitle(f'Reaction Time vs Lesion Volume')
# plt.title(f'| Foreperiod long r:{np.corrcoef(x_foreperiod, vals_foreperiod)[0,1]:.2f} | Go/No-go r:{np.corrcoef(x_gonogo, vals_gonogo)[0,1]:.2f} |')
# plt.savefig('beh.png')
# plt.close()


#######################################################################
#               3. Go/No-go RT distribution by group
#######################################################################

from scipy.stats import gaussian_kde

groups = part[1:, features.index('primary_lesion_location')]
y = part[1:, features.index('gonogo_median_rt')]
y = part[1:, features.index('foreperiod_median_rt')]

y = part[1:, features.index('gonogo_hexg_tau')]
y = part[1:, features.index('foreperiod_hexg_tau')]


# keep rows with both a group label and an RT
mask = (groups != '') & (y != '')
groups_valid = groups[mask]
rt_valid = y[mask].astype(float)

group_names = sorted(np.unique(groups_valid))

# x_grid = np.linspace(rt_valid.min(), rt_valid.max(), 500)
# step = .5  # baseline spacing; peaks are height 1, so <1 overlaps, >1 leaves a gap

# plt.figure(figsize=(9, 1 + 1.2 * len(group_names) + 2))
# colours = pale2bluecmap.reversed()(np.linspace(0, 0.8, len(group_names)))

# for i, (g, c) in enumerate(zip(group_names, colours)):
#     vals = rt_valid[groups_valid == g]
#     dens = gaussian_kde(vals)(x_grid)
#     dens = dens / dens.max()          # peak height = 1
#     baseline = i * step               # shift each group up
#     y = dens + baseline
#     plt.fill_between(x_grid, baseline, y, color=c, alpha=0.3)   # fill from shifted baseline
#     plt.plot(x_grid, y, color=c, linewidth=2.5)
#     plt.plot(x_grid, np.full_like(x_grid, baseline), color=c, linewidth=0.8)

# plt.yticks([i * step for i in range(len(group_names))],
#            [f'{g} (n={np.sum(groups_valid == g)})' for g in group_names])
# plt.xlabel('Foreperiod median RT (ms)')
# plt.title('Foreperiod RT distribution by primary lesion location')
# plt.gca().spines[['top', 'right', 'left']].set_visible(False)
# plt.xlim(rt_valid.min(), 1) # for foreperiod
# plt.tight_layout()
# plt.savefig('beh.png')
# plt.close()


# --- same data as boxplots, one coloured box per group ---
data_by_group = [rt_valid[groups_valid == g] for g in group_names]

plt.figure(figsize=(1 + 1.2 * len(group_names) + 2, 6))
bp = plt.boxplot(data_by_group, vert=True, patch_artist=True, widths=0.6,
                 positions=range(len(group_names)))

for i, c in enumerate(colours):
    bp['boxes'][i].set(facecolor=c, edgecolor=c, alpha=0.6, linewidth=1.5)
    bp['medians'][i].set(color=c, linewidth=2.5)
    for part_ in ('whiskers', 'caps'):
        for line in bp[part_][2 * i:2 * i + 2]:
            line.set(color=c, linewidth=1.5)
    bp['fliers'][i].set(marker='o', markerfacecolor=c, markeredgecolor=c, alpha=0.5)

plt.xticks(range(len(group_names)),
           [f'{g}\n(n={np.sum(groups_valid == g)})' for g in group_names])
plt.ylabel('Foreperiod median RT (ms)')
plt.title('gonogo RT distribution by primary lesion location')
plt.gca().spines[['top', 'right']].set_visible(False)
plt.ylim(rt_valid.min(), 1) # for foreperiod
plt.tight_layout()
plt.savefig('beh_box.png')
plt.close()



plt.show()