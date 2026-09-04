# CMR-MULTI — Data Inspection Report

- data_root: `<data_root>`  (exists=True)
- samples per view: 5

## 1-3. Per-view labels, voxel fractions, and image geometry

### CINE / SAX_TR
- image dir : `<data_root>/CINE_MULTI/SAX_TR/image`
- images=105  annos=105
- unique labels per case (first 5):
    CINE_SAX_001.nii: [0, 1, 2, 3]
    CINE_SAX_002.nii: [0, 1, 2, 3]
    CINE_SAX_003.nii: [0, 1, 2, 3]
    CINE_SAX_004.nii: [0, 1, 2, 3]
    CINE_SAX_005.nii: [0, 1, 2, 3]
- aggregate foreground voxel fraction per label:
    label 1:  48.3%  (1636454 vox)
    label 2:  28.7%  (971272 vox)
    label 3:  23.0%  (777185 vox)
- image geometry (first 5):
    CINE_SAX_001.nii: ndim=3 shape=(149, 144, 275) spacing=(1.25, 1.285, 0.328)
    CINE_SAX_002.nii: ndim=3 shape=(149, 144, 360) spacing=(1.101, 1.107, 0.245)
    CINE_SAX_003.nii: ndim=3 shape=(149, 144, 330) spacing=(1.07, 1.068, 0.243)
    CINE_SAX_004.nii: ndim=3 shape=(149, 144, 250) spacing=(1.29, 1.345, 0.361)
    CINE_SAX_005.nii: ndim=3 shape=(149, 144, 225) spacing=(1.355, 1.299, 0.357)

### CINE / 2CH_TR
- image dir : `<data_root>/CINE_MULTI/2CH_TR/image`
- images=105  annos=105
- unique labels per case (first 5):
    CINE_2CH_001.nii: [0, 1, 2]
    CINE_2CH_002.nii: [0, 1, 2]
    CINE_2CH_003.nii: [0, 1, 2]
    CINE_2CH_004.nii: [0, 1, 2]
    CINE_2CH_005.nii: [0, 1, 2]
- aggregate foreground voxel fraction per label:
    label 1:  53.4%  (776485 vox)
    label 2:  46.6%  (678318 vox)
- image geometry (first 5):
    CINE_2CH_001.nii: ndim=3 shape=(141, 131, 75) spacing=(1.126, 1.202, 0.135)
    CINE_2CH_002.nii: ndim=3 shape=(141, 131, 90) spacing=(1.13, 1.059, 0.112)
    CINE_2CH_003.nii: ndim=3 shape=(141, 131, 90) spacing=(1.017, 1.116, 0.112)
    CINE_2CH_004.nii: ndim=3 shape=(141, 131, 75) spacing=(1.358, 1.496, 0.135)
    CINE_2CH_005.nii: ndim=3 shape=(141, 131, 90) spacing=(1.064, 1.038, 0.112)

### CINE / 4CH_TR
- image dir : `<data_root>/CINE_MULTI/4CH_TR/image`
- images=105  annos=105
- unique labels per case (first 5):
    CINE_4CH_001.nii: [0, 1, 2, 3, 4, 5]
    CINE_4CH_002.nii: [0, 1, 2, 3, 4, 5]
    CINE_4CH_003.nii: [0, 1, 2, 3, 4, 5]
    CINE_4CH_004.nii: [0, 1, 2, 3, 4, 5]
    CINE_4CH_005.nii: [0, 1, 2, 3, 4, 5]
- aggregate foreground voxel fraction per label:
    label 1:  27.3%  (768321 vox)
    label 2:  15.6%  (440245 vox)
    label 3:  14.3%  (402360 vox)
    label 4:  19.2%  (540843 vox)
    label 5:  23.5%  (662508 vox)
- image geometry (first 5):
    CINE_4CH_001.nii: ndim=3 shape=(169, 155, 75) spacing=(1.346, 1.218, 0.135)
    CINE_4CH_002.nii: ndim=3 shape=(169, 155, 90) spacing=(1.065, 1.282, 0.112)
    CINE_4CH_003.nii: ndim=3 shape=(169, 155, 90) spacing=(1.104, 1.192, 0.112)
    CINE_4CH_004.nii: ndim=3 shape=(169, 155, 75) spacing=(1.344, 1.274, 0.135)
    CINE_4CH_005.nii: ndim=3 shape=(169, 155, 90) spacing=(1.032, 1.004, 0.112)

### LGE / SAX_TR
- image dir : `<data_root>/LGE_MULTI/SAX_TR/image`
- images=40  annos=40
- unique labels per case (first 5):
    LGE_SAX_001.nii: [0, 1, 2, 4]
    LGE_SAX_002.nii: [0, 1, 2, 4]
    LGE_SAX_003.nii: [0, 1, 2, 4]
    LGE_SAX_004.nii: [0, 1, 2, 4]
    LGE_SAX_005.nii: [0, 1, 2, 4]
- aggregate foreground voxel fraction per label:
    label 1:  31.1%  (109658 vox)
    label 2:  34.8%  (122613 vox)
    label 4:  34.1%  (120236 vox)
- image geometry (first 5):
    LGE_SAX_001.nii: ndim=3 shape=(200, 200, 10) spacing=(0.631, 0.579, 10.0)
    LGE_SAX_002.nii: ndim=3 shape=(200, 200, 10) spacing=(0.55, 0.492, 8.0)
    LGE_SAX_003.nii: ndim=3 shape=(200, 200, 10) spacing=(0.575, 0.581, 8.0)
    LGE_SAX_004.nii: ndim=3 shape=(200, 200, 10) spacing=(0.569, 0.546, 8.0)
    LGE_SAX_005.nii: ndim=3 shape=(200, 200, 10) spacing=(0.621, 0.647, 10.0)

### LGE / 2CH_TR
- image dir : `<data_root>/LGE_MULTI/2CH_TR/image`
- images=40  annos=40
- unique labels per case (first 5):
    LGE_2CH_001.nii: [0, 1, 2, 3]
    LGE_2CH_002.nii: [0, 1, 2, 3]
    LGE_2CH_003.nii: [0, 1, 2]
    LGE_2CH_004.nii: [0, 1, 2]
    LGE_2CH_005.nii: [0, 1, 2]
- aggregate foreground voxel fraction per label:
    label 1:  64.0%  (89888 vox)
    label 2:  35.9%  (50369 vox)
    label 3:   0.1%  (176 vox)
- image geometry (first 5):
    LGE_2CH_001.nii: ndim=3 shape=(200, 200, 3) spacing=(0.599, 0.619, 5.0)
    LGE_2CH_002.nii: ndim=3 shape=(200, 200, 3) spacing=(0.51, 0.858, 5.0)
    LGE_2CH_003.nii: ndim=3 shape=(200, 200, 3) spacing=(0.656, 0.53, 5.0)
    LGE_2CH_004.nii: ndim=3 shape=(200, 200, 3) spacing=(0.624, 0.545, 5.0)
    LGE_2CH_005.nii: ndim=3 shape=(200, 200, 3) spacing=(0.531, 0.737, 5.0)

### LGE / 4CH_TR
- image dir : `<data_root>/LGE_MULTI/4CH_TR/image`
- images=40  annos=40
- unique labels per case (first 5):
    LGE_4CH_001.nii: [0, 1, 2, 4]
    LGE_4CH_002.nii: [0, 1, 2, 4]
    LGE_4CH_003.nii: [0, 1, 2, 4]
    LGE_4CH_004.nii: [0, 1, 2, 4]
    LGE_4CH_005.nii: [0, 1, 2, 4]
- aggregate foreground voxel fraction per label:
    label 1:  40.7%  (67438 vox)
    label 2:  29.4%  (48712 vox)
    label 4:  29.9%  (49660 vox)
- image geometry (first 5):
    LGE_4CH_001.nii: ndim=3 shape=(200, 200, 3) spacing=(0.633, 0.652, 5.0)
    LGE_4CH_002.nii: ndim=3 shape=(200, 200, 3) spacing=(0.558, 0.541, 5.0)
    LGE_4CH_003.nii: ndim=3 shape=(200, 200, 3) spacing=(0.727, 0.557, 5.0)
    LGE_4CH_004.nii: ndim=3 shape=(200, 200, 3) spacing=(0.644, 0.622, 5.0)
    LGE_4CH_005.nii: ndim=3 shape=(200, 200, 3) spacing=(0.681, 0.647, 5.0)

### LGE / RAS_TR
- image dir : `<data_root>/LGE_MULTI/RAS_TR/image`
- images=80  annos=80
- unique labels per case (first 5):
    LGE_RAS_001.nii: [0, 1]
    LGE_RAS_002.nii: [0, 1]
    LGE_RAS_003.nii: [0, 1]
    LGE_RAS_004.nii: [0, 1]
    LGE_RAS_005.nii: [0, 1]
- aggregate foreground voxel fraction per label:
    label 1: 100.0%  (52728 vox)
- image geometry (first 5):
    LGE_RAS_001.nii: ndim=3 shape=(200, 200, 7) spacing=(1.175, 1.205, 9.778)
    LGE_RAS_002.nii: ndim=3 shape=(200, 200, 7) spacing=(1.155, 1.385, 9.778)
    LGE_RAS_003.nii: ndim=3 shape=(200, 200, 8) spacing=(1.165, 1.2, 9.778)
    LGE_RAS_004.nii: ndim=3 shape=(200, 200, 8) spacing=(1.23, 1.26, 9.778)
    LGE_RAS_005.nii: ndim=3 shape=(200, 200, 7) spacing=(1.195, 1.255, 9.778)

## SAX MYO/LV swap check (ring/hole heuristic)

### CINE SAX
- score_label1_is_ring(MYO): 0.1826068431625527
- score_label2_is_ring(MYO): 4.170091381946587e-05
- n_cases_used: 5
- => **myocardium (ring) is label 1**  => LV cavity is label 2

### LGE SAX
- score_label1_is_ring(MYO): 0.0
- score_label2_is_ring(MYO): 0.853427463439153
- n_cases_used: 5
- => **myocardium (ring) is label 2**  => LV cavity is label 1

## 4. CINE <-> LGE patient-ID pairing

- CINE patient IDs (105): ['001', '002', '003', '004', '005', '006', '007', '008', '009', '010']...
- LGE  patient IDs (80): ['001', '002', '003', '004', '005', '006', '007', '008', '009', '010']...
- intersection size: 80
- => pairing by numeric ID: POSSIBLE (overlap found)

## 5. dataset.xlsx sheet columns

### CINE xlsx: `dataset_train.xlsx`  (exists=True)
- sheets: ['SAX', '2CH', '4CH']
  - sheet 'SAX': 105 rows, columns = ['patient_id', 'image_path', 'anno_path', 'LVEF']
      first row: {'patient_id': np.int64(1), 'image_path': 'CINE_MULTI/SAX_TR/image/CINE_SAX_001.nii.gz', 'anno_path': 'CINE_MULTI/SAX_TR/anno/CINE_SAX_001.nii.gz', 'LVEF': '53.27%'}
  - sheet '2CH': 105 rows, columns = ['patient_id', 'image_path', 'anno_path']
      first row: {'patient_id': np.int64(1), 'image_path': 'CINE_MULTI/2CH_TR/image/CINE_2CH_001.nii.gz', 'anno_path': 'CINE_MULTI/2CH_TR/anno/CINE_2CH_001.nii.gz'}
  - sheet '4CH': 105 rows, columns = ['patient_id', 'image_path', 'anno_path']
      first row: {'patient_id': np.int64(1), 'image_path': 'CINE_MULTI/4CH_TR/image/CINE_4CH_001.nii.gz', 'anno_path': 'CINE_MULTI/4CH_TR/anno/CINE_4CH_001.nii.gz'}

### LGE xlsx: `dataset_lge.xlsx`  (exists=True)
- sheets: ['2CH', '4CH', 'SAX', 'RAS']
  - sheet '2CH': 40 rows, columns = ['编号', 'image_path', 'anno_path']
      first row: {'编号': np.int64(1), 'image_path': 'LGE_MULTI/2CH_TR/image/LGE_2CH_001.nii.gz', 'anno_path': 'LGE_MULTI/2CH_TR/anno/LGE_2CH_001.nii.gz'}
  - sheet '4CH': 40 rows, columns = ['编号', 'image_path', 'anno_path']
      first row: {'编号': np.int64(1), 'image_path': 'LGE_MULTI/4CH_TR/image/LGE_4CH_001.nii.gz', 'anno_path': 'LGE_MULTI/4CH_TR/anno/LGE_4CH_001.nii.gz'}
  - sheet 'SAX': 40 rows, columns = ['编号', 'image_path', 'anno_path', 'Scar_Quality']
      first row: {'编号': np.int64(1), 'image_path': 'LGE_MULTI/SAX_TR/image/LGE_SAX_001.nii.gz', 'anno_path': 'LGE_MULTI/SAX_TR/anno/LGE_SAX_001.nii.gz', 'Scar_Quality': np.float64(0.0)}
  - sheet 'RAS': 80 rows, columns = ['编号', 'image_path', 'anno_path']
      first row: {'编号': np.int64(1), 'image_path': 'LGE_MULTI/RAS_TR/image/LGE_RAS_001.nii.gz', 'anno_path': 'LGE_MULTI/RAS_TR/anno/LGE_RAS_001.nii.gz'}

