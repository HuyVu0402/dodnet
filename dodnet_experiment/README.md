# DoDNet experiment app

Folder này dùng để chạy thử weight DoDNet DynConv với dataset `0123456_spacing_same_test`.

Giao diện có:

- Radio chọn inference: `liver`, `kidney`, `hepaticvessel`, `pancreas`, `colon`, `lung`, `spleen`.
- Ô nhập/lọc tên case. Có thể nhập một phần tên như `case_00025`, `liver_94`, `spleen_10`.
- Checkbox bật/tắt post-processing.
- Checkbox bật/tắt hiển thị `organ` và `tumor` trong mô hình 3D.

Post-processing đang được áp theo từng task từ notebook bạn đưa:

- Liver: giữ connected component organ lớn nhất, opening 2D, giữ component lớn nhất từng slice, closing/fill 2D, tumor nằm trong organ và bỏ component nhỏ.
- Kidney: chọn cặp kidney tốt nhất theo trục H/W, tumor nằm trong kidney và bỏ component nhỏ.
- Hepatic vessel: bỏ tumor component nhỏ như `a_DynConv/postp.py`.
- Pancreas: giữ organ component lớn nhất, tumor nằm trong organ và bỏ tumor component nhỏ.
- Colon/Lung: giữ tumor component lớn nhất.
- Spleen: chọn component 2D gần anchor và smooth/fill 2D.

## Chạy local

```powershell
cd "D:\Khóa luận tốt nghiệp\DoDNet"
python -m dodnet_experiment.app `
  --data-root "D:\0123456_spacing_same_test" `
  --checkpoint "D:\Khóa luận tốt nghiệp\DoDNet\weight\MOTS_DynConv_weight_tumor_focus_continue_e60_e52.pth"
```

Mặc định app chạy Gradio tại `http://127.0.0.1:7860`.

## Chạy backend trên Kaggle, mở UI ở máy local

1. Upload/copy repo DoDNet vào `/kaggle/working/DoDNet`.
2. Mount hoặc add dataset sao cho có đường dẫn test, ví dụ `/kaggle/input/0123456-spacing-same-test`.
3. Upload weight, ví dụ `/kaggle/input/dodnet-weight/MOTS_DynConv_weight_tumor_focus_continue_e60_e52.pth`.
4. Trong notebook Kaggle chạy:

```python
%cd /kaggle/working/DoDNet
!pip install -q nibabel scikit-image plotly trimesh gradio
!python -m dodnet_experiment.app \
  --data-root /kaggle/input/0123456-spacing-same-test \
  --checkpoint /kaggle/input/dodnet-weight/MOTS_DynConv_weight_tumor_focus_continue_e60_e52.pth \
  --share
```

Gradio sẽ in ra một public URL. Mở URL đó trên máy local để điều khiển backend đang chạy ở Kaggle.

## Chạy suy luận dòng lệnh

```powershell
python -m dodnet_experiment.infer `
  --data-root "D:\0123456_spacing_same_test" `
  --checkpoint "D:\Khóa luận tốt nghiệp\DoDNet\weight\MOTS_DynConv_weight_tumor_focus_continue_e60_e52.pth" `
  --case-index 0 `
  --output-dir "D:\Khóa luận tốt nghiệp\DoDNet\dodnet_experiment\outputs"
```

Kết quả gồm file dự đoán NIfTI, metrics JSON và HTML 3D.
