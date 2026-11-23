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
# Per-patient summary table: lesion volume, the two REAL behavioural    #
# scores (Foreperiod_Long_tau, GoNoGo_tau -- no synthetic substrate     #
# scores), and a coarse, human-readable lesion location, all in one     #
# simple_stats_summary.tsv.                                             #
#                                                                       #
# Lesion volume: voxel count of the patient's own binary lesion mask    #
# (LESIONS/{subject}.nii.gz) x voxel volume from that image's own       #
# header -- the true total lesion volume, including any voxels outside  #
# the 400-ROI cortical parcellation (e.g. white matter/subcortical),    #
# unlike a volume reconstructed from lesion_loads.tsv alone which would #
# only cover the parcellated cortex.                                    #
#                                                                       #
# Lesion location: derived from Schaefer2018-400_lesion_loads.tsv's     #
# non-zero per-ROI overlap entries, collapsed to just THREE lobes x two  #
# hemispheres (6 labels total) crossed with hemisphere, e.g.            #
# "Right Frontal", "Left Parietal". The atlas's own "region" column      #
# (Schaefer2018-400_areas.txt) has 7 categories, folded down to 3 via    #
# REGION_LABEL:                                                         #
#   Frontal       <- Frontal, Orbitofrontal, Insula                     #
#   Temporal      <- Temporal                                           #
#   Parietal      <- Parietal, Occipital, Cingulate                     #
# Orbitofrontal -> Frontal is anatomically direct (same lobe). Occipital #
# -> Parietal is per explicit instruction. Insula -> Frontal and         #
# Cingulate -> Parietal are judgement calls, not purely anatomical:      #
# this atlas's Cingulate ROIs are all posterior/retrosplenial (PCC, RSC, #
# Cingm, Cingp -- no anterior cingulate present), which sit closest to   #
# medial parietal/precuneus, hence -> Parietal. Insula has no            #
# anterior/posterior split available either; folded -> Frontal based on #
# this project's own functional-network groupings, where insula ROIs    #
# (SalVenAttn/ContC networks) consistently co-occur with right-frontal   #
# PFC ROIs in fitted SBM blocks (e.g. the Hayling_inv right-frontal       #
# block) rather than with temporal ROIs. Revisit if a future lesion      #
# falls mostly in insula/cingulate alone and the 3-lobe call matters.    #
# NOTE: no separate "Motor cortex" category is produced -- the atlas's  #
# own coarse region grouping doesn't distinguish motor/premotor cortex   #
# from the rest of the frontal lobe, and ROI naming isn't consistent     #
# enough (some precentral ROIs fall under the SomMot network, others     #
# under DorsAttn) to split it out reliably; "Frontal" here includes      #
# motor cortex undifferentiated from the rest of the frontal lobe.      #
#                                                                       #
# Two location columns per patient:                                     #
#   lesion_location         -- every "Hemisphere Region" group with any #
#                               non-zero overlap, comma-separated,       #
#                               ordered by total overlap extent          #
#                               (descending). "Extent" per group = sum   #
#                               of per-ROI overlap percentages across    #
#                               all ROIs in that group -- a rough        #
#                               weighting, not a true volume.            #
#   primary_lesion_location -- Frontal vs Non-Frontal per hemisphere     #
#                               (4 possible values: "Right Frontal",     #
#                               "Left Frontal", "Right Non-Frontal",     #
#                               "Left Non-Frontal"), calibrated to        #
#                               reproduce participants.tsv's pre-         #
#                               existing Group_label column (RF/LF/      #
#                               RNF/LNF, presumed ground truth, origin   #
#                               external to this pipeline) as closely     #
#                               as possible:                             #
#                                                                       #
#   1. hemisphere = side with the greater TOTAL lesion-overlap volume    #
#      (overlap% x that ROI's true voxel volume from the atlas,         #
#      summed across all 400 ROIs) -- 98.9% agreement with Group_label's #
#      R/L alone (185/187 calibration subjects).                        #
#   2. within that hemisphere: Frontal if the volume inside Frontal +    #
#      Orbitofrontal ROIs exceeds 1/3 of that hemisphere's total          #
#      overlap volume, else Non-Frontal.                                 #
#                                                                       #
#   Insula and Cingulate are DELIBERATELY EXCLUDED from "Frontal" here   #
#   (unlike lesion_location's REGION_LABEL fold below) -- including      #
#   Insula was tested and caps accuracy at 92.5%; excluding it reaches   #
#   95.2% (178/187) exact 4-way agreement with Group_label among the     #
#   calibration subjects (187 = Foreperiod/GoNoGo union, Group_label in  #
#   RF/LF/RNF/LNF). This was an empirical grid search over candidate     #
#   region sets and thresholds against Group_label as ground truth, not  #
#   a theory-first choice -- see conversation history for the full       #
#   comparison (single-ROI rules, other region foldings, etc. all did    #
#   worse). Of the 9 residual mismatches: 4 are subjects with literally  #
#   ZERO overlap in any of the 400 ROIs, left blank here (consistent     #
#   with lesion_location's own "no overlap" convention) rather than      #
#   guessed -- an earlier ad-hoc calibration script scored these as a    #
#   match via an arbitrary 0>=0 hemisphere tie-break defaulting to       #
#   "Right", which inflated that run's figure to 97.3% (182/187); that   #
#   default isn't carried here since blank-when-uninformative is the     #
#   more honest behaviour. The other 5 looked like genuine ground-truth  #
#   edge cases at calibration time (near-zero or near-total frontal      #
#   overlap on the "wrong" side of the label, or bilateral lesions       #
#   where the hemisphere tie-break disagreed) rather than a missing      #
#   rule component.                                                     #
#                                                                       #
# usage: simple_stats_summary.py --data_path /data/patrik/RT/RTM        #
#                                                                       #
# authors: Bey, Patrik                                                  #
#                                                                       #
#########################################################################


#################################
#      prepare environment      #
#################################

import argparse
import csv
import os

import nibabel as nib
import numpy as np


#################################
#      LOGGING UTILITIES        #
#################################

def log_msg(_string):
    '''
    logging function printing date, scriptname & input string to stdout
    '''
    import datetime, sys
    print(f'{datetime.date.today().strftime("%a %B %d %H:%M:%S %Z %Y")} {str(os.path.basename(sys.argv[0]))}: {str(_string)}')


#################################
#       PARSE PARAMETERS        #
#################################

parser = argparse.ArgumentParser(
    description='Per-patient summary: lesion volume, Foreperiod_Long_tau/GoNoGo_tau behaviour '
                'scores, and a coarse lesion location derived from lesion_loads.tsv.'
)
parser.add_argument('--data_path', type=str, default='/data/patrik/RT/RTM',
                    help='Path to the data directory')
parser.add_argument('--repo_path', type=str,
                    default=os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')),
                    help='Path to the repo root (default: inferred from this script\'s location)')
parser.add_argument('--atlas', type=str, default='Schaefer2018-400', help='Atlas name')
parser.add_argument('--lesion_dir', type=str, default='LESIONS',
                    help='Name of the folder (inside data_path) containing binary lesion mask '
                         'NIfTIs (default: LESIONS)')
parser.add_argument('--lesion_loads', type=str, default=None,
                    help='Path to the per-ROI lesion-load table (default: '
                         '{data_path}/{atlas}_lesion_loads.tsv)')
parser.add_argument('--atlas_areas', type=str, default=None,
                    help='Path to the atlas areas file supplying the coarse region/hemisphere '
                         'grouping (default: {repo_path}/data/ATLAS/{atlas}_areas.txt)')
parser.add_argument('--participants', type=str, default=None,
                    help='Path to participants.tsv (default: {data_path}/participants.tsv)')
parser.add_argument('--id_col', type=str, default='participant_id',
                    help='participants.tsv column holding the subject id (default: participant_id)')
parser.add_argument('--out_path', type=str, default=None,
                    help='Output TSV path (default: {data_path}/simple_stats_summary.tsv)')
args = parser.parse_args()

lesion_dir         = os.path.join(args.data_path, args.lesion_dir)
lesion_loads_path  = args.lesion_loads or os.path.join(args.data_path, f'{args.atlas}_lesion_loads.tsv')
atlas_areas_path   = args.atlas_areas or os.path.join(args.repo_path, 'data', 'ATLAS', f'{args.atlas}_areas.txt')
participants_path  = args.participants or os.path.join(args.data_path, 'participants.tsv')
out_path            = args.out_path or os.path.join(args.data_path, 'simple_stats_summary.tsv')

BEHAVIOUR_COLS = ['Foreperiod_Long_tau', 'GoNoGo_tau']
REGION_LABEL   = {                                 # fold the atlas's 7 regions down to 3 lobes (see header)
    'Orbitofrontal': 'Frontal',
    'Insula':        'Frontal',
    'Occipital':     'Parietal',
    'Cingulate':     'Parietal',
}

log_msg(f"| START | Building simple_stats_summary.tsv")
log_msg(f"| UPDATE | Lesion masks: {lesion_dir}")
log_msg(f"| UPDATE | Lesion loads: {lesion_loads_path}")
log_msg(f"| UPDATE | participants.tsv: {participants_path}")


#################################
#   COARSE ROI -> (HEMI,REGION) #
#################################

with open(atlas_areas_path, newline='') as fh:
    reader = csv.reader(fh, delimiter='\t')
    next(reader)
    area_rows = list(reader)
# area_rows columns: label_hemi (e.g. 'FPole_1_L'), region (e.g. 'Frontal')
region_by_shortname = {row[0]: row[1] for row in area_rows}


def canon_from_lesion_loads(name):
    '''
    'DefaultA_FPole_1_L' -> 'FPole_1_L' (drop the leading network token,
    matching Schaefer2018-400_areas.txt's short-form 'label_hemi' column)
    '''
    return '_'.join(name.split('_')[1:])


with open(lesion_loads_path, newline='') as fh:
    reader    = csv.reader(fh, delimiter='\t')
    ll_header = reader.__next__()[1:]
    ll_rows   = list(reader)

roi_hemi_region = []   # per lesion_loads.tsv column: (hemisphere, region_label)
for h in ll_header:
    shortname = canon_from_lesion_loads(h)
    region    = region_by_shortname.get(shortname)
    hemi      = 'Right' if shortname.endswith('_R') else ('Left' if shortname.endswith('_L') else '?')
    if region is None:
        log_msg(f"| WARNING | No region found for ROI '{h}' (looked up as '{shortname}') -- skipping "
                f"from coarse-location grouping")
    roi_hemi_region.append((hemi, region))

n_unmapped = sum(1 for _, r in roi_hemi_region if r is None)
log_msg(f"| UPDATE | Mapped {len(ll_header) - n_unmapped}/{len(ll_header)} ROIs to a coarse "
        f"(hemisphere, region) group ({n_unmapped} unmapped)")


#################################
#   ROI VOLUMES (for primary_   #
#   lesion_location, volume-    #
#   weighted, see header)       #
#################################

atlas_nii_path = os.path.join(args.data_path, 'ATLAS', f'{args.atlas}.nii.gz')
atlas_img      = nib.load(atlas_nii_path)
atlas_data     = np.asarray(atlas_img.dataobj).astype(int)
atlas_zooms    = atlas_img.header.get_zooms()[:3]
atlas_voxel_vol = float(atlas_zooms[0]) * float(atlas_zooms[1]) * float(atlas_zooms[2])
# area_rows[i] / ll_header[i] / roi_hemi_region[i] are ROI id (i+1) by construction
# (confirmed: Schaefer2018-400_areas.txt row order == ROI label order == lesion_loads.tsv
# column order), so a plain bincount over ROI ids 1..400 lines up positionally with them.
roi_voxel_counts = np.bincount(atlas_data.ravel(), minlength=len(roi_hemi_region) + 1)[1:len(roi_hemi_region) + 1]
roi_volume = roi_voxel_counts * atlas_voxel_vol   # mm3, aligned with roi_hemi_region / ll_header
log_msg(f"| UPDATE | ROI volumes computed from {atlas_nii_path}")


#################################
#      LESION VOLUME PER        #
#      PATIENT (from masks)     #
#################################

volume_by_subject = {}
lesion_files = sorted(f for f in os.listdir(lesion_dir) if f.endswith('.nii.gz'))
for fname in lesion_files:
    subject = fname.split('.')[0]
    img     = nib.load(os.path.join(lesion_dir, fname))
    data    = np.asarray(img.dataobj)
    n_voxels = int((data > 0).sum())
    zooms    = img.header.get_zooms()[:3]
    voxel_vol = float(zooms[0]) * float(zooms[1]) * float(zooms[2])
    volume_by_subject[subject] = round(n_voxels * voxel_vol, 2)

log_msg(f"| UPDATE | Computed lesion volume for {len(volume_by_subject)} subjects (from {lesion_dir})")


#################################
#   COARSE LOCATION PER PATIENT #
#   (from lesion_loads.tsv)     #
#################################

FRONTAL_PRIMARY   = {'Frontal', 'Orbitofrontal'}   # Insula/Cingulate excluded -- see header
PRIMARY_THRESHOLD = 1.0 / 3.0   # fraction of dominant-hemisphere overlap volume

location_by_subject = {}   # subject -> (lesion_location str, primary_lesion_location str)
for row in ll_rows:
    subject = row[0]
    vals    = np.array([float(v) for v in row[1:]], dtype=np.float64)

    # ---- lesion_location: full ranked list, unchanged (extent-sum per group) ---- #
    extent_by_group = {}
    for (hemi, region), v in zip(roi_hemi_region, vals):
        if region is None or v <= 0:
            continue
        label = f'{hemi} {REGION_LABEL.get(region, region)}'
        extent_by_group[label] = extent_by_group.get(label, 0.0) + v

    if not extent_by_group:
        location_by_subject[subject] = ('', '')
        continue

    ranked = sorted(extent_by_group.items(), key=lambda kv: -kv[1])
    lesion_location = ', '.join(label for label, _ in ranked)

    # ---- primary_lesion_location: volume-weighted, calibrated against Group_label ---- #
    # (see header for the calibration result). overlap_vol[i] = this ROI's own
    # overlapped volume in mm3 (overlap% x roi_volume), not a raw percentage --
    # a small ROI at 100% overlap must not outweigh a large ROI at 40%.
    overlap_vol = (vals / 100.0) * roi_volume
    hemi_arr    = np.array([h for h, _ in roi_hemi_region])
    right_mask  = hemi_arr == 'Right'
    left_mask   = hemi_arr == 'Left'
    total_right = overlap_vol[right_mask].sum()
    total_left  = overlap_vol[left_mask].sum()

    if total_right == 0 and total_left == 0:
        primary_lesion_location = ''
    else:
        dominant_hemi = 'Right' if total_right >= total_left else 'Left'
        hemi_mask     = right_mask if dominant_hemi == 'Right' else left_mask
        hemi_total    = overlap_vol[hemi_mask].sum()
        frontal_mask  = np.array([r in FRONTAL_PRIMARY for _, r in roi_hemi_region])
        hemi_frontal  = overlap_vol[hemi_mask & frontal_mask].sum()
        frontal_frac  = hemi_frontal / hemi_total if hemi_total > 0 else 0.0
        lobe          = 'Frontal' if frontal_frac > PRIMARY_THRESHOLD else 'Non-Frontal'
        primary_lesion_location = f'{dominant_hemi} {lobe}'

    location_by_subject[subject] = (lesion_location, primary_lesion_location)

n_no_location = sum(1 for v in location_by_subject.values() if v[0] == '')
log_msg(f"| UPDATE | Computed coarse lesion location for {len(location_by_subject)} subjects "
        f"({n_no_location} with no overlap in any mapped ROI)")


#################################
#     BEHAVIOUR SCORES          #
#################################

with open(participants_path, newline='') as fh:
    part_rows = list(csv.DictReader(fh, delimiter='\t'))

behaviour_by_subject = {}
for row in part_rows:
    subject = row[args.id_col]
    behaviour_by_subject[subject] = {c: row.get(c, '') for c in BEHAVIOUR_COLS}


#################################
#      ASSEMBLE + SAVE TABLE    #
#################################

all_subjects = sorted(set(volume_by_subject) | set(location_by_subject) | set(behaviour_by_subject))

fieldnames = ['participant_id', 'lesion_volume_mm3'] + BEHAVIOUR_COLS + \
             ['lesion_location', 'primary_lesion_location']

n_written = 0
with open(out_path, 'w', newline='') as fh:
    writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter='\t')
    writer.writeheader()
    for subject in all_subjects:
        if subject not in volume_by_subject or subject not in location_by_subject:
            continue   # need at least a lesion mask + lesion_loads row to be worth a row
        loc, primary_loc = location_by_subject[subject]
        beh = behaviour_by_subject.get(subject, {c: '' for c in BEHAVIOUR_COLS})
        writer.writerow({
            'participant_id':          subject,
            'lesion_volume_mm3':       volume_by_subject[subject],
            **{c: beh.get(c, '') for c in BEHAVIOUR_COLS},
            'lesion_location':         loc,
            'primary_lesion_location': primary_loc,
        })
        n_written += 1

log_msg(f"| UPDATE | {n_written} patient rows written -> {out_path}")
log_msg(f"| FINISHED | simple_stats_summary.tsv saved -> {out_path}")
