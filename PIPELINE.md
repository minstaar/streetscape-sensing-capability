# Streetscape Sensing 실행 가이드

서울 상권별 거리 이미지 수집부터 특징 추출, 교차검증까지의 실행 순서입니다. 연구 배경과 해석은 [프로젝트 README](./README.md)에서, 공개된 결과는 [결과 폴더](./reports/)에서 확인할 수 있습니다.

## 실행 전 준비

- 저장소 루트에서 `python -m pip install -r requirements.txt`로 의존성을 설치합니다.
- 처음부터 실행하려면 서울시 상권 경계·분기별 지표와 상가 좌표 원본이 필요합니다. 각 스크립트 상단에서 요구하는 파일명과 경로를 확인합니다.
- 이미지를 새로 수집하려면 Google Street View Static API 키를 로컬 `.env`의 `GOOGLE_STREETVIEW_API_KEY`에 설정합니다.

## 실행 순서

상권 데이터 단계와 이미지 단계를 순서대로 실행한 뒤 통합 분석을 실행합니다. 스크립트 번호는 이전 실행 기록과의 대응을 위해 유지합니다.

| 단계 | 실행할 스크립트 | 주요 출력 |
| --- | --- | --- |
| 분석 대상 상권 선별 | [01](./scripts/01_filter_sangkwon.py) | `final_sangkwon_list.csv` |
| 매출·상권 지표 집계 | [02](./scripts/02_aggregate_sales.py) → [03](./scripts/03_process_features.py) | `sales_panel.csv`, `features_panel.csv` |
| 패널 병합 및 단면 변수 구축 | [05](./scripts/05_merge_panel.py) → [05b](./scripts/05b_cross_sectional.py) | `panel_final.csv`, `cross_sectional_data.csv` |
| 점포 방향의 Street View 이미지 수집 | [06d](./scripts/06d_collect_images_poi.py) | `data/images_poi/` |
| 촬영 연도 필터링 및 표본 보완 | [07b](./scripts/07b_filter_by_year.py) → [07c](./scripts/07c_restore_flagged.py) | `valid_image_sangkwon.csv`, 연도·복원 보고서 |
| 이미지 특징 추출 | [08 DINOv2](./scripts/08_extract_features.py) → [08b SegFormer](./scripts/08b_extract_segmentation.py) → [08c 텍스처·색·윤곽](./scripts/08c_extract_handcrafted.py) | `image_features_dino_poi.csv`, `image_segmentation_poi.csv`, `image_handcrafted_poi.csv` |
| 상권 단위 교차검증과 매출 분석 | [10](./scripts/10_capability_map.py) | `reports/capability_map.txt`, `capability_map_rq1.csv`, `capability_map_rq3.csv` |

## 분석만 다시 실행하기

`data/processed/`에 `panel_final.csv`, `cross_sectional_data.csv`, `valid_image_sangkwon.csv`와 08 계열에서 만든 이미지 특징 CSV가 있으면, 저장소 루트에서 다음 명령으로 결과를 재생성할 수 있습니다.

```sh
python scripts/10_capability_map.py
```

매출은 이미지의 추가 설명력을 살피는 RQ3의 결과 변수입니다. 이미지 단독 예측에 사용한 주요 상권 지표는 2019년 패널에서 가져옵니다. 식음료 비율은 05b에서 2024년 점포 자료로 계산하므로 이미지와 기준 시점이 다릅니다.

## 결과 및 이전 실험

- [통합 결과 요약](./reports/capability_map.txt) · [이미지 단독 예측](./reports/capability_map_rq1.csv) · [매출 추가 설명력](./reports/capability_map_rq3.csv)
- [촬영 연도 필터링](./reports/year_filter_report.csv) · [표본 복원](./reports/restore_report.csv)
- 시계열 기준 모델과 초기 분석은 [이전 결과](./reports/_archive/)와 [이전 스크립트](./scripts/_deprecated/)에 있습니다. 후속 인과 분석 구상은 [연구 설계 메모](./_archive_unused/연구설계_청사진.md)에 있습니다.
