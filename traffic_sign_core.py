from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

import cv2
import numpy as np


MAX_DISPLAY_DIMENSION = 1600
MAX_DOWNLOAD_BYTES = 8 * 1024 * 1024
TEMPLATE_MATCH_SIZE = 128
TOP_K = 3
TEMPLATE_TOP_K = 5
VIETNAM_MATCH_MIN_CONFIDENCE = 70.0
GTSRB_VISUAL_MIN_CONFIDENCE = 58.0
MAX_MANUAL_REGIONS = 12
MIN_MANUAL_REGION_SIZE = 18
USER_CORRECTION_MIN_CONFIDENCE = 55.0
USER_CORRECTIONS_DIR_NAME = "user_corrections"
USER_CORRECTIONS_FILE_NAME = "user_corrections.json"
GTSRB_DATASET_DIR_NAME = "traffic-sign-img"
BROWSER_UA = "Mozilla/5.0 TrafficSignRecognizer/3.0"
MANIFEST_FILE_NAME = "wikimedia_sign_catalog.json"


class ImageSourceError(Exception):
    """Raised when the uploaded image cannot be loaded."""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    architecture: str
    file_name: str
    input_size: Tuple[int, int]
    preprocessing: str
    fallback_file_names: Tuple[str, ...] = ()


@dataclass
class TemplateFeature:
    metadata: Dict[str, str]
    image: np.ndarray
    gray: np.ndarray
    edges: np.ndarray
    hist: np.ndarray
    color_mask: np.ndarray
    red_mask: np.ndarray
    blue_mask: np.ndarray
    yellow_mask: np.ndarray
    dark_mask: np.ndarray
    color_group: str
    shape_hint: str


GTSRB_LABELS: Dict[int, Dict[str, str]] = {
    0: {
        "label": "Giới hạn tốc độ 20 km/h",
        "category": "Giới hạn tốc độ",
        "description": "Biển quy định tốc độ tối đa 20 km/h.",
    },
    1: {
        "label": "Giới hạn tốc độ 30 km/h",
        "category": "Giới hạn tốc độ",
        "description": "Biển quy định tốc độ tối đa 30 km/h.",
    },
    2: {
        "label": "Giới hạn tốc độ 50 km/h",
        "category": "Giới hạn tốc độ",
        "description": "Biển quy định tốc độ tối đa 50 km/h.",
    },
    3: {
        "label": "Giới hạn tốc độ 60 km/h",
        "category": "Giới hạn tốc độ",
        "description": "Biển quy định tốc độ tối đa 60 km/h.",
    },
    4: {
        "label": "Giới hạn tốc độ 70 km/h",
        "category": "Giới hạn tốc độ",
        "description": "Biển quy định tốc độ tối đa 70 km/h.",
    },
    5: {
        "label": "Giới hạn tốc độ 80 km/h",
        "category": "Giới hạn tốc độ",
        "description": "Biển quy định tốc độ tối đa 80 km/h.",
    },
    6: {
        "label": "Hết giới hạn tốc độ 80 km/h",
        "category": "Hết hiệu lực",
        "description": "Biển kết thúc giới hạn tốc độ tối đa 80 km/h.",
    },
    7: {
        "label": "Giới hạn tốc độ 100 km/h",
        "category": "Giới hạn tốc độ",
        "description": "Biển quy định tốc độ tối đa 100 km/h.",
    },
    8: {
        "label": "Giới hạn tốc độ 120 km/h",
        "category": "Giới hạn tốc độ",
        "description": "Biển quy định tốc độ tối đa 120 km/h.",
    },
    9: {
        "label": "Cấm vượt",
        "category": "Biển cấm",
        "description": "Cấm các xe vượt nhau trên đoạn đường có biển.",
    },
    10: {
        "label": "Cấm xe trên 3,5 tấn vượt",
        "category": "Biển cấm",
        "description": "Cấm xe tải hoặc xe trên 3,5 tấn vượt.",
    },
    11: {
        "label": "Được ưu tiên tại giao lộ kế tiếp",
        "category": "Ưu tiên",
        "description": "Báo hiệu xe trên đường này có quyền ưu tiên tại giao lộ sắp tới.",
    },
    12: {
        "label": "Đường ưu tiên",
        "category": "Ưu tiên",
        "description": "Bắt đầu hoặc tiếp tục đoạn đường ưu tiên.",
    },
    13: {
        "label": "Nhường đường",
        "category": "Ưu tiên",
        "description": "Yêu cầu nhường đường cho phương tiện trên đường ưu tiên.",
    },
    14: {
        "label": "Dừng lại",
        "category": "Ưu tiên",
        "description": "Yêu cầu dừng hẳn trước khi đi tiếp.",
    },
    15: {
        "label": "Cấm xe",
        "category": "Biển cấm",
        "description": "Cấm các loại phương tiện đi vào.",
    },
    16: {
        "label": "Cấm xe trên 3,5 tấn",
        "category": "Biển cấm",
        "description": "Cấm xe có khối lượng trên 3,5 tấn.",
    },
    17: {
        "label": "Cấm đi ngược chiều",
        "category": "Biển cấm",
        "description": "Không được đi vào theo chiều đặt biển.",
    },
    18: {
        "label": "Nguy hiểm chung",
        "category": "Cảnh báo",
        "description": "Cảnh báo tình huống nguy hiểm chung phía trước.",
    },
    19: {
        "label": "Đường cong nguy hiểm bên trái",
        "category": "Cảnh báo",
        "description": "Cảnh báo đoạn đường cong nguy hiểm về bên trái.",
    },
    20: {
        "label": "Đường cong nguy hiểm bên phải",
        "category": "Cảnh báo",
        "description": "Cảnh báo đoạn đường cong nguy hiểm về bên phải.",
    },
    21: {
        "label": "Nhiều đường cong liên tiếp",
        "category": "Cảnh báo",
        "description": "Cảnh báo đoạn đường có hai hoặc nhiều đường cong liên tiếp.",
    },
    22: {
        "label": "Đường gồ ghề",
        "category": "Cảnh báo",
        "description": "Cảnh báo mặt đường không bằng phẳng hoặc có gờ.",
    },
    23: {
        "label": "Đường trơn",
        "category": "Cảnh báo",
        "description": "Cảnh báo mặt đường dễ trơn trượt.",
    },
    24: {
        "label": "Đường hẹp bên phải",
        "category": "Cảnh báo",
        "description": "Cảnh báo phần đường phía trước bị hẹp về bên phải.",
    },
    25: {
        "label": "Công trường",
        "category": "Cảnh báo",
        "description": "Cảnh báo khu vực đang thi công hoặc sửa chữa đường.",
    },
    26: {
        "label": "Tín hiệu đèn giao thông",
        "category": "Cảnh báo",
        "description": "Cảnh báo phía trước có đèn tín hiệu giao thông.",
    },
    27: {
        "label": "Người đi bộ",
        "category": "Cảnh báo",
        "description": "Cảnh báo khu vực có người đi bộ qua đường.",
    },
    28: {
        "label": "Trẻ em qua đường",
        "category": "Cảnh báo",
        "description": "Cảnh báo khu vực trường học hoặc nơi trẻ em thường qua đường.",
    },
    29: {
        "label": "Xe đạp qua đường",
        "category": "Cảnh báo",
        "description": "Cảnh báo khu vực xe đạp thường cắt ngang.",
    },
    30: {
        "label": "Đường có băng tuyết",
        "category": "Cảnh báo",
        "description": "Cảnh báo mặt đường có băng tuyết hoặc dễ trơn do thời tiết lạnh.",
    },
    31: {
        "label": "Động vật hoang dã băng qua",
        "category": "Cảnh báo",
        "description": "Cảnh báo khu vực có động vật hoang dã có thể băng qua đường.",
    },
    32: {
        "label": "Hết mọi giới hạn tốc độ và cấm vượt",
        "category": "Hết hiệu lực",
        "description": "Kết thúc các giới hạn tốc độ và lệnh cấm vượt trước đó.",
    },
    33: {
        "label": "Rẽ phải phía trước",
        "category": "Hiệu lệnh",
        "description": "Bắt buộc rẽ phải theo hướng phía trước.",
    },
    34: {
        "label": "Rẽ trái phía trước",
        "category": "Hiệu lệnh",
        "description": "Bắt buộc rẽ trái theo hướng phía trước.",
    },
    35: {
        "label": "Chỉ được đi thẳng",
        "category": "Hiệu lệnh",
        "description": "Bắt buộc tiếp tục đi thẳng.",
    },
    36: {
        "label": "Đi thẳng hoặc rẽ phải",
        "category": "Hiệu lệnh",
        "description": "Chỉ được đi thẳng hoặc rẽ phải.",
    },
    37: {
        "label": "Đi thẳng hoặc rẽ trái",
        "category": "Hiệu lệnh",
        "description": "Chỉ được đi thẳng hoặc rẽ trái.",
    },
    38: {
        "label": "Đi bên phải",
        "category": "Hiệu lệnh",
        "description": "Bắt buộc đi về phía bên phải vật cản hoặc đảo giao thông.",
    },
    39: {
        "label": "Đi bên trái",
        "category": "Hiệu lệnh",
        "description": "Bắt buộc đi về phía bên trái vật cản hoặc đảo giao thông.",
    },
    40: {
        "label": "Vòng xuyến bắt buộc",
        "category": "Hiệu lệnh",
        "description": "Bắt buộc đi theo chiều vòng xuyến.",
    },
    41: {
        "label": "Hết cấm vượt",
        "category": "Hết hiệu lực",
        "description": "Kết thúc lệnh cấm vượt trước đó.",
    },
    42: {
        "label": "Hết cấm xe trên 3,5 tấn vượt",
        "category": "Hết hiệu lực",
        "description": "Kết thúc lệnh cấm vượt dành cho xe trên 3,5 tấn.",
    },
}

# Keras flow_from_directory orders string folder names alphabetically by default.
# The notebooks train on folders "0"..."42", so output index 2 maps to folder "10".
GTSRB_OUTPUT_CLASS_IDS = [int(value) for value in sorted(str(class_id) for class_id in GTSRB_LABELS)]


class TrafficSignService:
    def __init__(self, base_dir: str) -> None:
        self.base_dir = base_dir
        self.generated_dir = os.path.join(base_dir, "static", "generated")
        self.template_dir = os.path.join(self.generated_dir, "templates")
        self.user_corrections_dir = os.path.join(self.generated_dir, USER_CORRECTIONS_DIR_NAME)
        self.user_corrections_manifest_path = os.path.join(self.user_corrections_dir, USER_CORRECTIONS_FILE_NAME)
        self.result_dir = os.path.join(base_dir, "static", "results")
        self.manifest_path = os.path.join(self.generated_dir, MANIFEST_FILE_NAME)
        self.gtsrb_dir = os.path.join(base_dir, GTSRB_DATASET_DIR_NAME)
        self.gtsrb_meta_dir = os.path.join(self.gtsrb_dir, "Meta")
        self.gtsrb_train_dir = os.path.join(self.gtsrb_dir, "Train")
        os.makedirs(self.result_dir, exist_ok=True)
        os.makedirs(self.user_corrections_dir, exist_ok=True)

        self.model_specs = (
            ModelSpec(
                key="cnn",
                display_name="CNN",
                architecture="Custom CNN",
                file_name="gtsrb_best_model.keras",
                input_size=(48, 48),
                preprocessing="zero_one",
            ),
            ModelSpec(
                key="efficientnetb3",
                display_name="EfficientNetB3",
                architecture="EfficientNetB3",
                file_name="final_gtsrb_b3.keras",
                fallback_file_names=("gtsrb_b3_best.keras",),
                input_size=(96, 96),
                preprocessing="raw_rgb",
            ),
        )

        self._tensorflow = None
        self._loaded_models: Dict[str, object] = {}
        self.sign_catalog = self._load_sign_catalog()
        self.sign_catalog_by_id = {str(sign["id"]): sign for sign in self.sign_catalog}
        self.user_corrections = self._load_user_correction_entries()
        self.template_library = self._build_template_library()
        self.gtsrb_template_library = self._build_gtsrb_template_library()

    def get_supported_signs(self) -> List[Dict[str, str]]:
        return self.sign_catalog

    def get_model_cards(self) -> List[Dict[str, object]]:
        return [self._model_card(spec) for spec in self.model_specs]

    def get_correction_options(self) -> List[Dict[str, str]]:
        return [
            {
                "id": str(sign["id"]),
                "display_code": str(sign["display_code"]),
                "label": str(sign["label"]),
                "category": str(sign["category"]),
                "image_url": str(sign["image_url"]),
                "search_text": str(sign["search_text"]),
            }
            for sign in self.sign_catalog
        ]

    def add_user_correction(self, sign_id: str, crop_image_url: str) -> Dict[str, object]:
        sign_id = str(sign_id or "").strip()
        sign = self.sign_catalog_by_id.get(sign_id)
        if not sign:
            raise ImageSourceError("Biển báo được chọn không hợp lệ.")

        crop_path = self._resolve_static_image_path(crop_image_url)
        image = cv2.imread(crop_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ImageSourceError("Không đọc được ảnh crop cần cập nhật.")

        token = uuid.uuid4().hex[:12]
        file_name = f"{sign_id}_{token}.jpg"
        saved_path = os.path.join(self.user_corrections_dir, file_name)
        normalized = self._normalize_template_image(image)
        cv2.imwrite(saved_path, normalized)

        entry = {
            "correction_id": token,
            "sign_id": sign_id,
            "display_code": sign["display_code"],
            "label": sign["label"],
            "category": sign["category"],
            "description": sign["description"],
            "purpose": sign["purpose"],
            "english_name": sign.get("english_name", ""),
            "detail_url": sign.get("detail_url", ""),
            "file_name": file_name,
            "image_url": f"/static/generated/{USER_CORRECTIONS_DIR_NAME}/{file_name}",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        entries = self._load_user_correction_entries()
        entries.append(entry)
        self._write_user_correction_entries(entries)
        self.user_corrections = entries

        feature = self._build_user_correction_feature(entry)
        if feature:
            self.template_library.append(feature)

        return {
            "status": "success",
            "message": f"Đã cập nhật mẫu cho biển {sign['display_code']} - {sign['label']}.",
            "correction": entry,
            "correction_count": len(entries),
        }

    def analyze_request(self, flask_request, source_type: Optional[str] = None) -> Dict[str, object]:
        source_type = source_type or "upload"
        selected_regions = self._parse_selected_regions(flask_request.form.get("regions"))

        if source_type in {"upload", "camera"}:
            file = flask_request.files.get("file")
            if file is None or file.filename == "":
                if source_type == "camera":
                    raise ImageSourceError("Chưa nhận được khung hình từ camera.")
                raise ImageSourceError("Bạn chưa chọn ảnh để dự đoán.")
            image = self._decode_image_bytes(file.read())
            source_label = "Camera máy tính" if source_type == "camera" else f"Tệp tải lên: {file.filename}"
            return self.analyze_image(image, source_label, selected_regions)

        if source_type == "url":
            image_url = (flask_request.form.get("image_url") or "").strip()
            if not image_url:
                raise ImageSourceError("Bạn chưa nhập URL ảnh online.")
            image = self._download_image(image_url)
            return self.analyze_image(image, f"URL online: {image_url}", selected_regions)

        raise ImageSourceError("Nguồn ảnh không hợp lệ. Hãy chọn tải ảnh, URL online hoặc camera.")

    def analyze_image(
        self,
        image: np.ndarray,
        source_label: str,
        selected_regions: Optional[Sequence[Dict[str, object]]] = None,
    ) -> Dict[str, object]:
        prepared = self._prepare_display_image(image)
        manual_boxes = self._manual_region_boxes(prepared, selected_regions or [])

        token = uuid.uuid4().hex[:10]
        source_name = f"source_{token}.jpg"
        annotated_name = f"annotated_{token}.jpg"
        source_path = os.path.join(self.result_dir, source_name)
        annotated_path = os.path.join(self.result_dir, annotated_name)
        cv2.imwrite(source_path, prepared)

        if manual_boxes:
            region_results = []
            for index, box in enumerate(manual_boxes, start=1):
                crop = self._crop_box(prepared, box)
                crop_name = f"crop_{token}_{index}.jpg"
                crop_path = os.path.join(self.result_dir, crop_name)
                cv2.imwrite(crop_path, crop)
                analysis = self._analyze_prepared_image(crop, force_whole_image=True)
                primary_result = self._select_region_primary_result(analysis)
                region_results.append(
                    {
                        **analysis,
                        "index": index,
                        "label": f"Khung {index}",
                        "box": self._box_dict(box),
                        "crop_image_url": f"/static/results/{crop_name}",
                        "primary_result": primary_result,
                    }
                )

            cv2.imwrite(annotated_path, self._draw_numbered_regions(prepared.copy(), manual_boxes))

            successful_region_count = sum(1 for region in region_results if region.get("status") == "success")
            successful_model_count = sum(int(region.get("successful_model_count") or 0) for region in region_results)
            status = "success" if successful_region_count else "error"
            summary = self._build_regions_summary(region_results)

            return {
                "status": status,
                "summary": summary,
                "source_label": source_label,
                "source_image_url": f"/static/results/{source_name}",
                "annotated_image_url": f"/static/results/{annotated_name}",
                "regions": region_results,
                "selected_region_count": len(region_results),
                "model_count": len(self.model_specs) * len(region_results),
                "successful_model_count": successful_model_count,
                "successful_region_count": successful_region_count,
                "gtsrb_class_count": len(GTSRB_LABELS),
                "supported_sign_count": len(self.sign_catalog),
            }

        analysis = self._analyze_prepared_image(prepared)
        annotated_match = analysis.pop("annotated_match", None)
        cv2.imwrite(annotated_path, self._draw_template_match(prepared.copy(), annotated_match))

        return {
            **analysis,
            "source_label": source_label,
            "source_image_url": f"/static/results/{source_name}",
            "annotated_image_url": f"/static/results/{annotated_name}",
            "model_count": len(analysis.get("models") or []),
            "gtsrb_class_count": len(GTSRB_LABELS),
            "supported_sign_count": len(self.sign_catalog),
        }

    def _analyze_prepared_image(self, prepared: np.ndarray, force_whole_image: bool = False) -> Dict[str, object]:
        template_matches = self._match_vietnam_templates(prepared, force_whole_image=force_whole_image)
        gtsrb_matches = self._match_gtsrb_templates(prepared, force_whole_image=force_whole_image)
        best_template = template_matches[0] if template_matches else None
        model_image = self._extract_model_image(prepared, template_matches, gtsrb_matches)

        model_results = [
            self._predict_with_model(spec, model_image, best_template, template_matches[:TEMPLATE_TOP_K])
            for spec in self.model_specs
        ]
        best_template = self._with_template_reliability(
            self._select_vietnam_match(template_matches, model_results) or best_template
        )
        fused_gtsrb = self._build_fused_gtsrb_result(model_results, gtsrb_matches)
        for result in model_results:
            result["vietnam_match"] = best_template
            result["vietnam_top"] = template_matches[:TEMPLATE_TOP_K]
            result["gtsrb_match"] = gtsrb_matches[0] if gtsrb_matches else None
            result["gtsrb_visual_top"] = gtsrb_matches[:TOP_K]
            result["gtsrb_fused_result"] = fused_gtsrb
            result["primary_result"] = self._build_primary_result(result, best_template, fused_gtsrb)

        annotated_match = best_template if best_template and best_template.get("is_reliable") else (gtsrb_matches[0] if gtsrb_matches else None)

        successful = [item for item in model_results if item["status"] == "success"]
        status = "success" if successful or best_template else "error"
        summary = self._build_summary(successful, model_results, best_template)

        return {
            "status": status,
            "summary": summary,
            "models": model_results,
            "vietnam_match": best_template,
            "vietnam_top": template_matches[:TEMPLATE_TOP_K],
            "gtsrb_match": gtsrb_matches[0] if gtsrb_matches else None,
            "gtsrb_visual_top": gtsrb_matches[:TOP_K],
            "gtsrb_fused_result": fused_gtsrb,
            "model_count": len(model_results),
            "successful_model_count": len(successful),
            "annotated_match": annotated_match,
        }

    def _parse_selected_regions(self, raw_regions: Optional[str]) -> List[Dict[str, object]]:
        if not raw_regions:
            return []

        try:
            payload = json.loads(raw_regions)
        except json.JSONDecodeError as exc:
            raise ImageSourceError("Dữ liệu khung nhận diện không hợp lệ.") from exc

        if not isinstance(payload, list):
            raise ImageSourceError("Dữ liệu khung nhận diện phải là một danh sách.")

        regions = [item for item in payload if isinstance(item, dict)]
        return regions[:MAX_MANUAL_REGIONS]

    def _manual_region_boxes(
        self,
        image: np.ndarray,
        selected_regions: Sequence[Dict[str, object]],
    ) -> List[Tuple[int, int, int, int]]:
        if not selected_regions:
            return []

        height, width = image.shape[:2]
        boxes: List[Tuple[int, int, int, int]] = []

        for region in selected_regions[:MAX_MANUAL_REGIONS]:
            try:
                x = float(region.get("x", 0.0))
                y = float(region.get("y", 0.0))
                w = float(region.get("w", region.get("size", 0.0)))
                h = float(region.get("h", region.get("size", w)))
            except (TypeError, ValueError):
                continue

            if w <= 0 or h <= 0:
                continue

            if max(abs(x), abs(y), abs(w), abs(h)) <= 1.5:
                x *= width
                y *= height
                w *= width
                h *= height

            x0 = max(0, min(width - 1, int(round(x))))
            y0 = max(0, min(height - 1, int(round(y))))
            x1 = max(x0 + 1, min(width, int(round(x + w))))
            y1 = max(y0 + 1, min(height, int(round(y + h))))

            box_w = x1 - x0
            box_h = y1 - y0
            if box_w < MIN_MANUAL_REGION_SIZE or box_h < MIN_MANUAL_REGION_SIZE:
                continue

            boxes.append((x0, y0, box_w, box_h))

        if selected_regions and not boxes:
            raise ImageSourceError("Các khung nhận diện quá nhỏ hoặc nằm ngoài ảnh.")

        return boxes

    def _crop_box(self, image: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
        x, y, w, h = box
        crop = image[y : y + h, x : x + w]
        return crop if crop.size else image

    def _box_dict(self, box: Tuple[int, int, int, int]) -> Dict[str, int]:
        x, y, w, h = box
        return {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}

    def _select_region_primary_result(self, analysis: Dict[str, object]) -> Optional[Dict[str, object]]:
        for model in analysis.get("models") or []:
            primary = model.get("primary_result") if isinstance(model, dict) else None
            if isinstance(primary, dict) and primary.get("label"):
                return primary

        vietnam_match = analysis.get("vietnam_match")
        if isinstance(vietnam_match, dict) and vietnam_match.get("label"):
            return {
                "source": "vietnam_template",
                "label": f"{vietnam_match.get('display_code', '')} - {vietnam_match.get('label', '')}".strip(" -"),
                "confidence": vietnam_match.get("confidence"),
                "category": vietnam_match.get("category", ""),
                "description": vietnam_match.get("purpose") or vietnam_match.get("description", ""),
                "class_id": vietnam_match.get("id", ""),
                "source_label": "203 template wiki",
                "image_url": vietnam_match.get("image_url", ""),
            }

        return None

    def _build_regions_summary(self, regions: Sequence[Dict[str, object]]) -> str:
        if not regions:
            return "Chưa có khung nhận diện nào."

        highlights = []
        for region in regions:
            index = region.get("index", "?")
            primary = region.get("primary_result") or {}
            label = primary.get("label") if isinstance(primary, dict) else None
            confidence = primary.get("confidence") if isinstance(primary, dict) else None
            if label and confidence is not None:
                highlights.append(f"Khung {index}: {label} ({confidence}%)")
                continue

            summary = str(region.get("summary") or "").strip()
            if summary:
                highlights.append(f"Khung {index}: {summary}")
            else:
                highlights.append(f"Khung {index}: chưa có kết quả rõ ràng")

        return " | ".join(highlights)

    def _predict_with_model(
        self,
        spec: ModelSpec,
        image: np.ndarray,
        best_template: Optional[Dict[str, object]],
        template_top: Sequence[Dict[str, object]],
    ) -> Dict[str, object]:
        base_result = self._model_card(spec)

        try:
            model = self._load_model(spec)
            batch = self._prepare_model_input(image, spec)
        except Exception as exc:
            return {
                **base_result,
                "status": "error",
                "error": self._friendly_error(exc),
                "vietnam_match": best_template,
                "vietnam_top": list(template_top),
            }

        try:
            raw_prediction = model.predict(batch, verbose=0)
            probabilities = self._as_probability_vector(raw_prediction)
            top_predictions = self._top_predictions(probabilities)
        except Exception as exc:
            return {
                **base_result,
                "status": "error",
                "error": self._friendly_error(exc),
                "vietnam_match": best_template,
                "vietnam_top": list(template_top),
            }

        return {
            **base_result,
            "status": "success",
            "top_prediction": top_predictions[0],
            "top_k": top_predictions,
            "vietnam_match": best_template,
            "vietnam_top": list(template_top),
        }

    def _extract_model_image(
        self,
        image: np.ndarray,
        template_matches: Sequence[Dict[str, object]],
        gtsrb_matches: Sequence[Dict[str, object]],
    ) -> np.ndarray:
        selected_match = self._select_crop_match(template_matches, gtsrb_matches)
        if not selected_match:
            return image

        box = selected_match.get("box") or {}
        x = int(box.get("x", 0))
        y = int(box.get("y", 0))
        w = int(box.get("w", image.shape[1]))
        h = int(box.get("h", image.shape[0]))
        if w < 20 or h < 20:
            return image

        image_area = image.shape[0] * image.shape[1]
        box_area = w * h
        if box_area >= image_area * 0.98:
            return image

        pad = int(max(w, h) * 0.06)
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(image.shape[1], x + w + pad)
        y1 = min(image.shape[0], y + h + pad)
        crop = image[y0:y1, x0:x1]
        return crop if crop.size else image

    def _select_crop_match(
        self,
        template_matches: Sequence[Dict[str, object]],
        gtsrb_matches: Sequence[Dict[str, object]],
    ) -> Optional[Dict[str, object]]:
        best_vietnam = template_matches[0] if template_matches else None
        best_gtsrb = gtsrb_matches[0] if gtsrb_matches else None

        if best_vietnam and float(best_vietnam.get("confidence") or 0.0) >= VIETNAM_MATCH_MIN_CONFIDENCE:
            return best_vietnam
        if best_gtsrb and float(best_gtsrb.get("confidence") or 0.0) >= 35.0:
            return best_gtsrb
        return best_vietnam or best_gtsrb

    def _with_template_reliability(
        self,
        match: Optional[Dict[str, object]],
    ) -> Optional[Dict[str, object]]:
        if not match:
            return None

        enriched = dict(match)
        confidence = float(enriched.get("confidence") or 0.0)
        min_confidence = USER_CORRECTION_MIN_CONFIDENCE if enriched.get("source") == "user_correction" else VIETNAM_MATCH_MIN_CONFIDENCE
        enriched["is_reliable"] = confidence >= min_confidence
        enriched["min_reliable_confidence"] = min_confidence
        return enriched

    def _build_primary_result(
        self,
        model_result: Dict[str, object],
        best_template: Optional[Dict[str, object]],
        fused_gtsrb: Optional[Dict[str, object]] = None,
    ) -> Optional[Dict[str, object]]:
        if model_result.get("status") != "success":
            return None

        if best_template and best_template.get("is_reliable"):
            return {
                "source": "vietnam_template",
                "label": f"{best_template.get('display_code', '')} - {best_template.get('label', '')}".strip(" -"),
                "confidence": best_template.get("confidence"),
                "category": best_template.get("category", ""),
                "description": best_template.get("purpose") or best_template.get("description", ""),
                "class_id": best_template.get("id", ""),
                "source_label": best_template.get("source_label", "203 template wiki"),
                "image_url": best_template.get("image_url", ""),
            }

        if fused_gtsrb:
            return fused_gtsrb

        top_prediction = model_result.get("top_prediction") or {}
        visual_match = model_result.get("gtsrb_match") or {}
        visual_class_id = visual_match.get("class_id")
        visual_confidence = float(visual_match.get("confidence") or 0.0)
        top_confidence = float(top_prediction.get("confidence") or 0.0)

        if visual_class_id is not None and int(visual_class_id) == int(top_prediction.get("class_id", -1)):
            source_label = "Keras + GTSRB Meta"
        elif visual_confidence >= GTSRB_VISUAL_MIN_CONFIDENCE and top_confidence < 65.0:
            return {
                "source": "gtsrb_visual",
                "label": visual_match.get("label", "Không rõ"),
                "confidence": visual_match.get("confidence", 0.0),
                "category": visual_match.get("category", ""),
                "description": visual_match.get("description", ""),
                "class_id": visual_match.get("class_id", ""),
                "source_label": "So khớp GTSRB Meta",
                "image_url": visual_match.get("image_url", ""),
            }
        else:
            source_label = "GTSRB 43 lớp"

        return {
            "source": "gtsrb",
            "label": top_prediction.get("label", "Không rõ"),
            "confidence": top_prediction.get("confidence", 0.0),
            "category": top_prediction.get("category", ""),
            "description": top_prediction.get("description", ""),
            "class_id": top_prediction.get("class_id", ""),
            "source_label": source_label,
            "image_url": top_prediction.get("image_url", ""),
        }

    def _build_fused_gtsrb_result(
        self,
        model_results: Sequence[Dict[str, object]],
        gtsrb_matches: Sequence[Dict[str, object]],
    ) -> Optional[Dict[str, object]]:
        scores: Dict[int, float] = {}
        confidences: Dict[int, float] = {}

        for result in model_results:
            if result.get("status") != "success":
                continue
            model_weight = 1.15 if result.get("key") == "cnn" else 0.85
            for prediction in result.get("top_k") or []:
                class_id = int(prediction.get("class_id"))
                rank = int(prediction.get("rank") or 1)
                rank_weight = max(0.55, 1.0 - (rank - 1) * 0.16)
                confidence = float(prediction.get("confidence") or 0.0)
                scores[class_id] = scores.get(class_id, 0.0) + confidence * model_weight * rank_weight
                confidences[class_id] = max(confidences.get(class_id, 0.0), confidence)

        for index, match in enumerate(gtsrb_matches[:TOP_K]):
            confidence = float(match.get("confidence") or 0.0)
            if confidence < 34.0:
                continue
            class_id = int(match.get("class_id"))
            visual_weight = max(0.35, 0.80 - index * 0.18)
            scores[class_id] = scores.get(class_id, 0.0) + confidence * visual_weight
            confidences[class_id] = max(confidences.get(class_id, 0.0), confidence)

        if not scores:
            return None

        class_id = max(scores, key=scores.get)
        metadata = GTSRB_LABELS[class_id]
        support_bonus = min(8.0, scores[class_id] / 80.0)
        confidence = round(min(100.0, confidences.get(class_id, 0.0) + support_bonus), 2)
        equivalent = self._find_vietnam_equivalent(metadata["label"])
        return {
            "source": "gtsrb_fused",
            "label": metadata["label"],
            "confidence": confidence,
            "category": metadata["category"],
            "description": metadata["description"],
            "class_id": class_id,
            "source_label": "Keras + GTSRB Meta",
            "image_url": self._gtsrb_reference_image_url(class_id),
            "vietnam_equivalent": equivalent,
        }

    def _find_vietnam_equivalent(self, label: str) -> Optional[Dict[str, object]]:
        normalized = self._normalize_text(label)
        for sign in self.sign_catalog:
            if self._normalize_text(str(sign.get("label") or "")) == normalized:
                return {
                    "id": sign["id"],
                    "display_code": sign["display_code"],
                    "label": sign["label"],
                    "category": sign["category"],
                    "description": sign["description"],
                    "purpose": sign["purpose"],
                    "image_url": sign["image_url"],
                }
        return None

    def _normalize_text(self, value: str) -> str:
        return re.sub(r"\s+", " ", (value or "").strip().lower())

    def _load_sign_catalog(self) -> List[Dict[str, str]]:
        if not os.path.exists(self.manifest_path):
            return []

        try:
            with open(self.manifest_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception:
            return []

        entries = payload.get("entries", payload) if isinstance(payload, dict) else payload
        if not isinstance(entries, list):
            return []

        catalog: List[Dict[str, str]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue

            sign_id = str(entry.get("id") or "").strip()
            if not sign_id:
                continue

            display_code = str(entry.get("display_code") or self._display_code(sign_id))
            label = str(entry.get("label") or f"Biển {display_code}")
            category = str(entry.get("category") or "Biển báo giao thông")
            english_name = str(entry.get("english_name") or "")
            description = str(entry.get("description") or f"Biển số {display_code}: {label}.")
            purpose = str(entry.get("purpose") or self._build_purpose(category, label, english_name))
            image_url = f"/static/generated/templates/{sign_id}.png"

            catalog.append(
                {
                    "id": sign_id,
                    "display_code": display_code,
                    "label": label,
                    "category": category,
                    "description": description,
                    "purpose": purpose,
                    "english_name": english_name,
                    "image_url": image_url,
                    "detail_url": str(entry.get("detail_url") or ""),
                    "search_text": (
                        f"{sign_id} {display_code} {label} {category} {english_name} {purpose}"
                    ).lower(),
                }
            )

        return catalog

    def _build_template_library(self) -> List[TemplateFeature]:
        library: List[TemplateFeature] = []
        for sign in self.sign_catalog:
            image_path = os.path.join(self.template_dir, f"{sign['id']}.png")
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                continue

            normalized = self._normalize_template_image(image)
            gray, edges, hist, color_mask, red_mask, blue_mask, yellow_mask, dark_mask = self._extract_match_features(normalized)
            color_group, shape_hint = self._visual_hints(red_mask, blue_mask, yellow_mask)
            library.append(
                TemplateFeature(
                    metadata=sign,
                    image=normalized,
                    gray=gray,
                    edges=edges,
                    hist=hist,
                    color_mask=color_mask,
                    red_mask=red_mask,
                    blue_mask=blue_mask,
                    yellow_mask=yellow_mask,
                    dark_mask=dark_mask,
                    color_group=color_group,
                    shape_hint=shape_hint,
                )
            )

        for entry in self.user_corrections:
            feature = self._build_user_correction_feature(entry)
            if feature:
                library.append(feature)

        return library

    def _load_user_correction_entries(self) -> List[Dict[str, object]]:
        if not os.path.exists(self.user_corrections_manifest_path):
            return []

        try:
            with open(self.user_corrections_manifest_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception:
            return []

        entries = payload.get("entries", payload) if isinstance(payload, dict) else payload
        if not isinstance(entries, list):
            return []

        return [entry for entry in entries if isinstance(entry, dict)]

    def _write_user_correction_entries(self, entries: Sequence[Dict[str, object]]) -> None:
        payload = {
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "entry_count": len(entries),
            "entries": list(entries),
        }
        with open(self.user_corrections_manifest_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    def _build_user_correction_feature(self, entry: Dict[str, object]) -> Optional[TemplateFeature]:
        sign_id = str(entry.get("sign_id") or "").strip()
        sign = self.sign_catalog_by_id.get(sign_id)
        if not sign:
            return None

        file_name = os.path.basename(str(entry.get("file_name") or ""))
        image_path = os.path.join(self.user_corrections_dir, file_name)
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            return None

        normalized = self._normalize_template_image(image)
        gray, edges, hist, color_mask, red_mask, blue_mask, yellow_mask, dark_mask = self._extract_match_features(normalized)
        color_group, shape_hint = self._visual_hints(red_mask, blue_mask, yellow_mask)
        metadata = {
            **sign,
            "source": "user_correction",
            "source_label": "Dữ liệu cập nhật",
            "correction_id": str(entry.get("correction_id") or ""),
            "image_url": str(entry.get("image_url") or sign["image_url"]),
        }
        return TemplateFeature(
            metadata=metadata,
            image=normalized,
            gray=gray,
            edges=edges,
            hist=hist,
            color_mask=color_mask,
            red_mask=red_mask,
            blue_mask=blue_mask,
            yellow_mask=yellow_mask,
            dark_mask=dark_mask,
            color_group=color_group,
            shape_hint=shape_hint,
        )

    def _resolve_static_image_path(self, image_url: str) -> str:
        path = urlparse(str(image_url or "")).path
        if not path.startswith("/static/"):
            raise ImageSourceError("Ảnh crop cập nhật phải nằm trong thư mục static của ứng dụng.")

        relative = path.lstrip("/").replace("/", os.sep)
        candidate = os.path.abspath(os.path.join(self.base_dir, relative))
        static_root = os.path.abspath(os.path.join(self.base_dir, "static"))
        if not (candidate == static_root or candidate.startswith(static_root + os.sep)):
            raise ImageSourceError("Đường dẫn ảnh crop không hợp lệ.")
        if not os.path.exists(candidate):
            raise ImageSourceError("Không tìm thấy ảnh crop cần cập nhật.")

        return candidate

    def _build_gtsrb_template_library(self) -> List[TemplateFeature]:
        library: List[TemplateFeature] = []
        for class_id, metadata in GTSRB_LABELS.items():
            image_path = self._gtsrb_reference_image_path(class_id)
            if not image_path:
                continue

            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                continue

            normalized = self._normalize_template_image(image)
            gray, edges, hist, color_mask, red_mask, blue_mask, yellow_mask, dark_mask = self._extract_match_features(normalized)
            color_group, shape_hint = self._visual_hints(red_mask, blue_mask, yellow_mask)
            sign = {
                "id": str(class_id),
                "class_id": class_id,
                "display_code": str(class_id),
                "label": metadata["label"],
                "category": metadata["category"],
                "description": metadata["description"],
                "purpose": metadata["description"],
                "english_name": "",
                "image_url": self._gtsrb_reference_image_url(class_id),
                "detail_url": "",
            }
            library.append(
                TemplateFeature(
                    metadata=sign,
                    image=normalized,
                    gray=gray,
                    edges=edges,
                    hist=hist,
                    color_mask=color_mask,
                    red_mask=red_mask,
                    blue_mask=blue_mask,
                    yellow_mask=yellow_mask,
                    dark_mask=dark_mask,
                    color_group=color_group,
                    shape_hint=shape_hint,
                )
            )

        return library

    def _gtsrb_reference_image_path(self, class_id: int) -> Optional[str]:
        candidates = (
            os.path.join(self.gtsrb_meta_dir, f"{class_id}.png"),
            os.path.join(self.base_dir, "Meta", f"{class_id}.png"),
        )
        for candidate in candidates:
            if os.path.exists(candidate):
                return candidate
        return None

    def _gtsrb_reference_image_url(self, class_id: int) -> str:
        if os.path.exists(os.path.join(self.gtsrb_meta_dir, f"{class_id}.png")):
            return f"/traffic-sign-img/Meta/{class_id}.png"
        if os.path.exists(os.path.join(self.base_dir, "Meta", f"{class_id}.png")):
            return f"/Meta/{class_id}.png"
        return ""

    def _download_image(self, image_url: str) -> np.ndarray:
        parsed = urlparse(image_url)
        if parsed.scheme not in {"http", "https"}:
            raise ImageSourceError("URL ảnh phải bắt đầu bằng http:// hoặc https://.")

        request = Request(image_url, headers={"User-Agent": BROWSER_UA})
        try:
            with urlopen(request, timeout=20) as response:
                content_type = response.headers.get("Content-Type", "")
                payload = response.read(MAX_DOWNLOAD_BYTES + 1)
        except Exception as exc:
            raise ImageSourceError(f"Không tải được ảnh online: {exc}") from exc

        if len(payload) > MAX_DOWNLOAD_BYTES:
            raise ImageSourceError("Ảnh online quá lớn. Hãy dùng ảnh dưới 8MB.")

        content_type_lower = content_type.lower()
        if "image" in content_type_lower and "svg" not in content_type_lower:
            return self._decode_image_bytes(payload)

        if "html" in content_type_lower or payload.lstrip()[:1] == b"<":
            html = payload.decode("utf-8", errors="replace")
            extracted = self._extract_image_url_from_html(image_url, html)
            if extracted:
                return self._download_image(extracted)

        try:
            return self._decode_image_bytes(payload)
        except ImageSourceError:
            pass

        raise ImageSourceError("URL không trả về dữ liệu ảnh hợp lệ.")

    def _extract_image_url_from_html(self, base_url: str, html: str) -> Optional[str]:
        candidates: List[Tuple[int, str]] = []

        meta_patterns = (
            r'<meta[^>]+property=["\']og:image(?::secure_url)?["\'][^>]+content=["\']([^"\']+)["\']',
            r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image(?::secure_url)?["\']',
            r'<meta[^>]+name=["\']twitter:image(?::src)?["\'][^>]+content=["\']([^"\']+)["\']',
            r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']twitter:image(?::src)?["\']',
        )
        for pattern in meta_patterns:
            for candidate in re.findall(pattern, html, flags=re.IGNORECASE):
                normalized = self._normalize_download_url(base_url, candidate)
                if normalized:
                    candidates.append((80 + self._score_image_url(normalized), normalized))

        for tag in re.findall(r"<img\b[^>]*>", html, flags=re.IGNORECASE):
            attrs = {
                key.lower(): value
                for key, value in re.findall(r'([\w:-]+)\s*=\s*["\']([^"\']+)["\']', tag)
            }
            for attr_name in ("src", "data-src", "data-original", "data-lazy-src", "data-url"):
                normalized = self._normalize_download_url(base_url, attrs.get(attr_name, ""))
                if normalized:
                    candidates.append((self._score_image_url(normalized), normalized))

            srcset = attrs.get("srcset") or attrs.get("data-srcset") or ""
            for item in srcset.split(","):
                normalized = self._normalize_download_url(base_url, item.strip().split(" ")[0])
                if normalized:
                    candidates.append((self._score_image_url(normalized) + 8, normalized))

        seen = set()
        ordered = []
        for score, candidate in sorted(candidates, key=lambda item: item[0], reverse=True):
            if candidate in seen:
                continue
            seen.add(candidate)
            ordered.append((score, candidate))

        return ordered[0][1] if ordered else None

    def _normalize_download_url(self, base_url: str, candidate: str) -> Optional[str]:
        candidate = (candidate or "").strip()
        if not candidate or candidate.startswith("data:"):
            return None
        if candidate.startswith("//"):
            candidate = f"https:{candidate}"
        candidate = urljoin(base_url, candidate)
        return candidate if urlparse(candidate).scheme in {"http", "https"} else None

    def _score_image_url(self, candidate: str) -> int:
        lower = candidate.lower()
        score = 0
        if re.search(r"\.(png|jpe?g|webp|bmp|svg)(\?|$)", lower):
            score += 30
        if any(token in lower for token in ("upload", "media", "commons", "generated", "template", "traffic", "sign", "bien", "giao-thong", "duong")):
            score += 20
        if any(token in lower for token in ("logo", "icon", "avatar", "sprite", "placeholder", "favicon", "ads", "banner")):
            score -= 35
        return score

    def _match_vietnam_templates(self, image: np.ndarray, force_whole_image: bool = False) -> List[Dict[str, object]]:
        if not self.template_library:
            return []

        candidates = self._candidate_boxes(image, force_whole_image)
        best_by_id: Dict[str, Dict[str, object]] = {}

        for box in candidates:
            x, y, w, h = box
            crop = image[y : y + h, x : x + w]
            if crop.size == 0:
                continue

            candidate_image = self._normalize_candidate_image(crop)
            (
                candidate_gray,
                candidate_edges,
                candidate_hist,
                candidate_mask,
                candidate_red,
                candidate_blue,
                candidate_yellow,
                candidate_dark,
            ) = self._extract_match_features(candidate_image)
            candidate_color, candidate_shape = self._visual_hints(candidate_red, candidate_blue, candidate_yellow)

            for template in self.template_library:
                score = self._template_score(
                    candidate_gray,
                    candidate_edges,
                    candidate_hist,
                    candidate_mask,
                    candidate_red,
                    candidate_blue,
                    candidate_yellow,
                    candidate_dark,
                    candidate_color,
                    candidate_shape,
                    template,
                )
                sign_id = template.metadata["id"]
                existing = best_by_id.get(sign_id)
                if existing is None or score > float(existing["confidence"]):
                    best_by_id[sign_id] = self._template_result(template, score, box)

        ordered = sorted(best_by_id.values(), key=lambda item: item["confidence"], reverse=True)
        return ordered[:TEMPLATE_TOP_K]

    def _match_gtsrb_templates(self, image: np.ndarray, force_whole_image: bool = False) -> List[Dict[str, object]]:
        if not self.gtsrb_template_library:
            return []

        candidates = self._candidate_boxes(image, force_whole_image)
        best_by_id: Dict[str, Dict[str, object]] = {}

        for box in candidates:
            x, y, w, h = box
            crop = image[y : y + h, x : x + w]
            if crop.size == 0:
                continue

            candidate_image = self._normalize_candidate_image(crop)
            (
                candidate_gray,
                candidate_edges,
                candidate_hist,
                candidate_mask,
                candidate_red,
                candidate_blue,
                candidate_yellow,
                candidate_dark,
            ) = self._extract_match_features(candidate_image)
            candidate_color, candidate_shape = self._visual_hints(candidate_red, candidate_blue, candidate_yellow)

            for template in self.gtsrb_template_library:
                score = self._template_score(
                    candidate_gray,
                    candidate_edges,
                    candidate_hist,
                    candidate_mask,
                    candidate_red,
                    candidate_blue,
                    candidate_yellow,
                    candidate_dark,
                    candidate_color,
                    candidate_shape,
                    template,
                )
                sign_id = template.metadata["id"]
                existing = best_by_id.get(sign_id)
                if existing is None or score > float(existing["confidence"]):
                    best_by_id[sign_id] = self._template_result(template, score, box)

        ordered = sorted(best_by_id.values(), key=lambda item: item["confidence"], reverse=True)
        return ordered[:TOP_K]

    def _candidate_boxes(self, image: np.ndarray, force_whole_image: bool = False) -> List[Tuple[int, int, int, int]]:
        height, width = image.shape[:2]
        whole_image = (0, 0, width, height)
        if force_whole_image:
            return [whole_image]

        boxes = self._detect_sign_candidates(image)
        if whole_image not in boxes:
            boxes.append(whole_image)
        return boxes

    def _detect_sign_candidates(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        height, width = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        masks = [
            self._red_mask(hsv),
            cv2.inRange(hsv, np.array([88, 45, 45]), np.array([135, 255, 255])),
            cv2.inRange(hsv, np.array([14, 45, 70]), np.array([42, 255, 255])),
        ]
        masks.append(cv2.bitwise_or(cv2.bitwise_or(masks[0], masks[1]), masks[2]))
        kernel = np.ones((5, 5), np.uint8)
        boxes: List[Tuple[int, int, int, int]] = []
        min_area = max(160.0, width * height * 0.00035)
        image_area = float(max(1, width * height))

        for color_index, raw_mask in enumerate(masks):
            mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)
                if area < min_area:
                    continue

                x, y, w, h = cv2.boundingRect(contour)
                if w < 24 or h < 24:
                    continue

                aspect_ratio = w / float(max(1, h))
                if not 0.35 <= aspect_ratio <= 2.8:
                    continue
                if color_index == 2 and not 0.45 <= aspect_ratio <= 1.65:
                    continue

                fill_ratio = cv2.countNonZero(raw_mask[y : y + h, x : x + w]) / float(max(1, w * h))
                box_area_ratio = (w * h) / image_area
                perimeter = cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True) if perimeter > 0 else contour
                if fill_ratio < 0.018:
                    continue
                if box_area_ratio > 0.22 and fill_ratio < 0.075:
                    continue
                if color_index == 2 and len(approx) == 4 and box_area_ratio > 0.08 and fill_ratio < 0.18:
                    continue
                if fill_ratio > 0.88 and min(w, h) < 120:
                    continue
                if (x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2) and (w * h) > width * height * 0.05:
                    continue

                pad = int(max(w, h) * 0.18)
                x0 = max(0, x - pad)
                y0 = max(0, y - pad)
                x1 = min(width, x + w + pad)
                y1 = min(height, y + h + pad)
                boxes.append((x0, y0, max(1, x1 - x0), max(1, y1 - y0)))

        if not boxes:
            boxes.append((0, 0, width, height))

        return self._dedupe_boxes(boxes)

    def _dedupe_boxes(self, boxes: Sequence[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
        ordered = sorted(boxes, key=lambda box: box[2] * box[3], reverse=True)
        kept: List[Tuple[int, int, int, int]] = []
        for box in ordered:
            if any(self._iou(box, existing) > 0.72 for existing in kept):
                continue
            kept.append(box)
        return kept[:12]

    def _normalize_template_image(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3 and image.shape[2] == 4:
            alpha = image[:, :, 3]
            bgr = image[:, :, :3]
            coords = cv2.findNonZero((alpha > 8).astype(np.uint8) * 255)
            if coords is not None:
                x, y, w, h = cv2.boundingRect(coords)
                bgr = bgr[y : y + h, x : x + w]
                alpha = alpha[y : y + h, x : x + w]
            white = np.full_like(bgr, 255)
            blend = alpha[:, :, None].astype(np.float32) / 255.0
            image = (bgr.astype(np.float32) * blend + white.astype(np.float32) * (1.0 - blend)).astype(np.uint8)
        elif image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 3:
            image = image.copy()
        else:
            image = image[:, :, :3].copy()

        return self._fit_square(image, TEMPLATE_MATCH_SIZE)

    def _normalize_candidate_image(self, image: np.ndarray) -> np.ndarray:
        crop = image.copy()
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = self._red_mask(hsv)
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array([88, 45, 45]), np.array([135, 255, 255])))
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array([14, 45, 70]), np.array([42, 255, 255])))

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_score = 0.0
        crop_area = float(max(1, crop.shape[0] * crop.shape[1]))
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < max(25.0, crop_area * 0.0008):
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < 10 or h < 10:
                continue
            fill_ratio = cv2.countNonZero(mask[y : y + h, x : x + w]) / float(max(1, w * h))
            box_area_ratio = (w * h) / crop_area
            if box_area_ratio > 0.35 and fill_ratio < 0.10:
                continue
            score = (w * h) * (0.30 + min(fill_ratio, 0.85))
            if score > best_score:
                best_score = score
                best_box = (x, y, w, h)

        if best_box is None:
            coords = cv2.findNonZero(mask)
            best_box = cv2.boundingRect(coords) if coords is not None else None

        if best_box is not None:
            x, y, w, h = best_box
            pad = int(max(w, h) * 0.12)
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(crop.shape[1], x + w + pad)
            y1 = min(crop.shape[0], y + h + pad)
            crop = crop[y0:y1, x0:x1]

        return self._fit_square(crop, TEMPLATE_MATCH_SIZE)

    def _fit_square(self, image: np.ndarray, size: int) -> np.ndarray:
        height, width = image.shape[:2]
        if height == 0 or width == 0:
            return np.full((size, size, 3), 255, dtype=np.uint8)

        scale = (size - 10) / float(max(height, width))
        resized = cv2.resize(
            image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        canvas = np.full((size, size, 3), 255, dtype=np.uint8)
        y0 = (size - resized.shape[0]) // 2
        x0 = (size - resized.shape[1]) // 2
        canvas[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
        return canvas

    def _extract_match_features(
        self, image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(gray, 60, 150)

        red_mask = self._red_mask(hsv)
        blue_mask = cv2.inRange(hsv, np.array([88, 45, 45]), np.array([135, 255, 255]))
        yellow_mask = cv2.inRange(hsv, np.array([14, 45, 70]), np.array([42, 255, 255]))
        dark_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 115, 130]))

        kernel = np.ones((3, 3), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        saturated = cv2.inRange(hsv, np.array([0, 35, 35]), np.array([180, 255, 255]))
        color_mask = cv2.bitwise_or(saturated, dark_mask)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        hist = cv2.calcHist([hsv], [0, 1, 2], None, [24, 16, 8], [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist)
        return gray, edges, hist, color_mask, red_mask, blue_mask, yellow_mask, dark_mask

    def _template_score(
        self,
        candidate_gray: np.ndarray,
        candidate_edges: np.ndarray,
        candidate_hist: np.ndarray,
        candidate_mask: np.ndarray,
        candidate_red: np.ndarray,
        candidate_blue: np.ndarray,
        candidate_yellow: np.ndarray,
        candidate_dark: np.ndarray,
        candidate_color: str,
        candidate_shape: str,
        template: TemplateFeature,
    ) -> float:
        hist_score = cv2.compareHist(candidate_hist, template.hist, cv2.HISTCMP_CORREL)
        hist_score = max(0.0, min(1.0, (float(hist_score) + 1.0) / 2.0))
        gray_score = self._normalized_correlation(candidate_gray, template.gray)
        edge_score = self._normalized_correlation(candidate_edges, template.edges)
        mask_score = self._mask_iou(candidate_mask, template.color_mask)
        color_score = self._channel_score(
            (
                (candidate_red, template.red_mask, 1.15),
                (candidate_blue, template.blue_mask, 1.0),
                (candidate_yellow, template.yellow_mask, 1.0),
                (candidate_dark, template.dark_mask, 1.35),
            )
        )
        icon_score = self._shape_score(candidate_dark, template.dark_mask)
        shape_score = 1.0 if candidate_shape == template.shape_hint else 0.62
        if candidate_shape == "unknown" or template.shape_hint == "unknown":
            shape_score = 0.78

        score = max(
            0.0,
            min(
                100.0,
                (
                    color_score * 0.38
                    + mask_score * 0.17
                    + icon_score * 0.18
                    + edge_score * 0.12
                    + gray_score * 0.07
                    + hist_score * 0.04
                    + shape_score * 0.04
                )
                * 100.0,
            ),
        )
        if candidate_color != "unknown" and template.color_group != "unknown" and candidate_color != template.color_group:
            score *= 0.55
        if candidate_shape != "unknown" and template.shape_hint != "unknown" and candidate_shape != template.shape_hint:
            score *= 0.70
        return score

    def _channel_score(self, channels: Sequence[Tuple[np.ndarray, np.ndarray, float]]) -> float:
        scores = []
        weights = []
        for candidate, template, weight in channels:
            candidate_area = cv2.countNonZero(candidate) / float(max(1, candidate.shape[0] * candidate.shape[1]))
            template_area = cv2.countNonZero(template) / float(max(1, template.shape[0] * template.shape[1]))
            max_area = max(candidate_area, template_area)
            if max_area < 0.01:
                continue
            iou = self._mask_iou(candidate, template)
            presence = 1.0 - abs(candidate_area - template_area) / max(max_area, 0.01)
            scores.append(iou * 0.78 + max(0.0, presence) * 0.22)
            weights.append(weight * (1.0 + min(max_area * 4.0, 1.0)))

        if not scores:
            return 0.0

        return float(np.average(scores, weights=weights))

    def _shape_score(self, candidate_mask: np.ndarray, template_mask: np.ndarray) -> float:
        candidate_area = cv2.countNonZero(candidate_mask) / float(max(1, candidate_mask.shape[0] * candidate_mask.shape[1]))
        template_area = cv2.countNonZero(template_mask) / float(max(1, template_mask.shape[0] * template_mask.shape[1]))
        if max(candidate_area, template_area) < 0.012:
            return 1.0 if abs(candidate_area - template_area) < 0.012 else 0.25
        if min(candidate_area, template_area) < 0.012:
            return 0.18

        candidate_contours, _ = cv2.findContours(candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        template_contours, _ = cv2.findContours(template_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not candidate_contours or not template_contours:
            return 0.0

        candidate_contour = max(candidate_contours, key=cv2.contourArea)
        template_contour = max(template_contours, key=cv2.contourArea)
        distance = cv2.matchShapes(candidate_contour, template_contour, cv2.CONTOURS_MATCH_I1, 0.0)
        return max(0.0, min(1.0, 1.0 / (1.0 + float(distance))))

    def _visual_hints(self, red_mask: np.ndarray, blue_mask: np.ndarray, yellow_mask: np.ndarray) -> Tuple[str, str]:
        area = float(max(1, red_mask.shape[0] * red_mask.shape[1]))
        color_counts = {
            "red": cv2.countNonZero(red_mask),
            "blue": cv2.countNonZero(blue_mask),
            "yellow": cv2.countNonZero(yellow_mask),
        }
        color_group = max(color_counts, key=color_counts.get)
        if color_counts[color_group] / area < 0.035:
            color_group = "unknown"

        if color_group == "red":
            shape_mask = red_mask
        elif color_group == "blue":
            shape_mask = blue_mask
        elif color_group == "yellow":
            shape_mask = yellow_mask
        else:
            shape_mask = cv2.bitwise_or(cv2.bitwise_or(red_mask, blue_mask), yellow_mask)

        contours, _ = cv2.findContours(shape_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return color_group, "unknown"

        contour = max(contours, key=cv2.contourArea)
        contour_area = cv2.contourArea(contour)
        if contour_area <= 8:
            return color_group, "unknown"

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True) if perimeter > 0 else contour
        vertices = len(approx)
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / float(max(1, h))
        circularity = 4.0 * np.pi * contour_area / float(max(1e-6, perimeter * perimeter))

        if vertices == 3:
            shape_hint = "triangle"
        elif circularity > 0.68 and 0.72 <= aspect_ratio <= 1.32:
            shape_hint = "circle"
        elif vertices == 4:
            shape_hint = "square" if 0.75 <= aspect_ratio <= 1.25 else "rectangle"
        elif 0.72 <= aspect_ratio <= 1.32 and circularity > 0.52:
            shape_hint = "circle"
        else:
            shape_hint = "unknown"

        return color_group, shape_hint

    def _template_result(self, template: TemplateFeature, score: float, box: Tuple[int, int, int, int]) -> Dict[str, object]:
        metadata = template.metadata
        x, y, w, h = box
        source = metadata.get("source", "vietnam_template")
        confidence = round(float(score), 2)
        return {
            "id": metadata["id"],
            "class_id": int(metadata.get("class_id", metadata["id"])) if str(metadata.get("class_id", metadata["id"])).isdigit() else metadata.get("class_id", metadata["id"]),
            "display_code": metadata["display_code"],
            "label": metadata["label"],
            "category": metadata["category"],
            "description": metadata["description"],
            "purpose": metadata["purpose"],
            "english_name": metadata.get("english_name", ""),
            "image_url": metadata["image_url"],
            "detail_url": metadata.get("detail_url", ""),
            "source": source,
            "source_label": metadata.get("source_label", "203 template wiki"),
            "correction_id": metadata.get("correction_id", ""),
            "confidence": confidence,
            "box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
        }

    def _select_vietnam_match(
        self,
        template_matches: Sequence[Dict[str, object]],
        model_results: Sequence[Dict[str, object]],
    ) -> Optional[Dict[str, object]]:
        if not template_matches:
            return None

        label_votes: Dict[str, int] = {}
        for result in model_results:
            if result.get("status") != "success":
                continue
            prediction = result.get("top_prediction") or {}
            label = str(prediction.get("label") or "").strip().lower()
            confidence = float(prediction.get("confidence") or 0.0)
            if label and confidence >= 55.0:
                label_votes[label] = label_votes.get(label, 0) + 1

        agreed_labels = {label for label, count in label_votes.items() if count >= 2}
        for match in template_matches:
            match_label = str(match.get("label") or "").strip().lower()
            if match_label in agreed_labels:
                boosted = dict(match)
                boosted["confidence"] = round(min(100.0, float(boosted["confidence"]) + 6.0), 2)
                return boosted

        return template_matches[0]

    def _draw_template_match(self, image: np.ndarray, match: Optional[Dict[str, object]]) -> np.ndarray:
        if not match:
            return image

        box = match.get("box") or {}
        x = int(box.get("x", 0))
        y = int(box.get("y", 0))
        w = int(box.get("w", image.shape[1]))
        h = int(box.get("h", image.shape[0]))
        color = (37, 99, 235)
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 3)

        label = f"{match.get('display_code', '')} {float(match.get('confidence', 0.0)):.1f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        label_y = y - 8 if y > th + 16 else y + h + th + 12
        cv2.rectangle(image, (x, label_y - th - 10), (x + tw + 12, label_y + 4), color, -1)
        cv2.putText(image, label, (x + 6, label_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        return image

    def _draw_numbered_regions(self, image: np.ndarray, boxes: Sequence[Tuple[int, int, int, int]]) -> np.ndarray:
        colors = (
            (37, 99, 235),
            (15, 159, 110),
            (245, 183, 0),
            (220, 38, 38),
            (124, 58, 237),
            (8, 145, 178),
        )

        for index, box in enumerate(boxes, start=1):
            x, y, w, h = box
            color = colors[(index - 1) % len(colors)]
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 3)

            label = str(index)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
            badge_w = max(34, tw + 18)
            badge_h = max(34, th + 16)
            x1 = min(image.shape[1], x + badge_w)
            y1 = min(image.shape[0], y + badge_h)
            cv2.rectangle(image, (x, y), (x1, y1), color, -1)
            cv2.putText(
                image,
                label,
                (x + 9, y + badge_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return image

    def _red_mask(self, hsv: np.ndarray) -> np.ndarray:
        lower_red_1 = np.array([0, 45, 45], dtype=np.uint8)
        upper_red_1 = np.array([12, 255, 255], dtype=np.uint8)
        lower_red_2 = np.array([165, 45, 45], dtype=np.uint8)
        upper_red_2 = np.array([180, 255, 255], dtype=np.uint8)
        return cv2.bitwise_or(cv2.inRange(hsv, lower_red_1, upper_red_1), cv2.inRange(hsv, lower_red_2, upper_red_2))

    def _normalized_correlation(self, first: np.ndarray, second: np.ndarray) -> float:
        first_float = first.astype(np.float32)
        second_float = second.astype(np.float32)
        if first_float.shape != second_float.shape:
            second_float = cv2.resize(second_float, (first_float.shape[1], first_float.shape[0]), interpolation=cv2.INTER_AREA)

        first_std = float(np.std(first_float))
        second_std = float(np.std(second_float))
        if first_std < 1e-6 or second_std < 1e-6:
            difference = float(np.mean(np.abs(first_float - second_float)))
            return max(0.0, min(1.0, 1.0 - difference / 255.0))

        first_centered = first_float - float(np.mean(first_float))
        second_centered = second_float - float(np.mean(second_float))
        correlation = float(np.mean(first_centered * second_centered) / (first_std * second_std))
        return max(0.0, min(1.0, (correlation + 1.0) / 2.0))

    def _mask_iou(self, first: np.ndarray, second: np.ndarray) -> float:
        if first.shape != second.shape:
            second = cv2.resize(second, (first.shape[1], first.shape[0]), interpolation=cv2.INTER_NEAREST)
        first_bool = first > 0
        second_bool = second > 0
        union = np.logical_or(first_bool, second_bool).sum()
        if union == 0:
            return 0.0
        intersection = np.logical_and(first_bool, second_bool).sum()
        return float(intersection) / float(union)

    def _iou(self, first: Tuple[int, int, int, int], second: Tuple[int, int, int, int]) -> float:
        x1, y1, w1, h1 = first
        x2, y2, w2, h2 = second
        xa = max(x1, x2)
        ya = max(y1, y2)
        xb = min(x1 + w1, x2 + w2)
        yb = min(y1 + h1, y2 + h2)
        inter_w = max(0, xb - xa)
        inter_h = max(0, yb - ya)
        inter_area = inter_w * inter_h
        if inter_area <= 0:
            return 0.0
        union = w1 * h1 + w2 * h2 - inter_area
        return inter_area / float(max(1, union))

    def _display_code(self, sign_id: str) -> str:
        match = re.search(r"\d", sign_id or "")
        if not match:
            return sign_id or ""
        return (sign_id or "")[match.start() :]

    def _build_purpose(self, category: str, label: str, english_name: str) -> str:
        category_lower = (category or "").lower()
        english = (english_name or "").lower()
        label_lower = (label or "biển báo").lower()

        if "cấm" in category_lower or english.startswith("no "):
            return f"Dùng để thông báo điều cấm hoặc hạn chế: {label_lower}."
        if "cảnh báo" in category_lower or "warning" in category_lower:
            return f"Dùng để cảnh báo nguy hiểm phía trước, yêu cầu người tham gia giao thông chú ý: {label_lower}."
        if "hiệu lệnh" in category_lower:
            return f"Dùng để bắt buộc người tham gia giao thông thực hiện theo hiệu lệnh: {label_lower}."
        if "chỉ dẫn" in category_lower:
            return f"Dùng để chỉ dẫn hướng đi, khu vực hoặc dịch vụ liên quan: {label_lower}."
        if "ưu tiên" in category_lower:
            return f"Dùng để quy định quyền ưu tiên hoặc nhường đường: {label_lower}."
        if "limit" in english:
            return f"Dùng để giới hạn theo nội dung ghi trên biển: {label_lower}."
        return f"Dùng để báo hiệu giao thông theo nội dung: {label_lower}."

    def _load_model(self, spec: ModelSpec):
        if spec.key in self._loaded_models:
            return self._loaded_models[spec.key]

        model_path = self._resolve_model_path(spec)
        if model_path is None:
            searched = ", ".join((spec.file_name, *spec.fallback_file_names))
            raise FileNotFoundError(f"Không tìm thấy file model: {searched}")

        tf = self._load_tensorflow()
        model = tf.keras.models.load_model(model_path, compile=False)
        self._loaded_models[spec.key] = model
        return model

    def _load_tensorflow(self):
        if self._tensorflow is not None:
            return self._tensorflow

        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        try:
            import tensorflow as tf
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Chưa cài TensorFlow. Chạy `pip install -r requirements.txt` rồi mở lại app."
            ) from exc

        tf.get_logger().setLevel("ERROR")
        self._tensorflow = tf
        return tf

    def _resolve_model_path(self, spec: ModelSpec) -> Optional[str]:
        for file_name in (spec.file_name, *spec.fallback_file_names):
            candidate = os.path.join(self.base_dir, file_name)
            if os.path.exists(candidate):
                return candidate
        return None

    def _model_card(self, spec: ModelSpec) -> Dict[str, object]:
        model_path = self._resolve_model_path(spec)
        return {
            "key": spec.key,
            "name": spec.display_name,
            "architecture": spec.architecture,
            "model_file": os.path.basename(model_path) if model_path else spec.file_name,
            "available": model_path is not None,
            "input_size": f"{spec.input_size[0]}x{spec.input_size[1]}",
            "template_library_count": len(self.sign_catalog) if hasattr(self, "sign_catalog") else 0,
            "gtsrb_reference_count": len(self.gtsrb_template_library) if hasattr(self, "gtsrb_template_library") else 0,
        }

    def _prepare_model_input(self, image: np.ndarray, spec: ModelSpec) -> np.ndarray:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, spec.input_size, interpolation=cv2.INTER_AREA)
        array = resized.astype(np.float32)

        if spec.preprocessing == "zero_one":
            array /= 255.0
        elif spec.preprocessing != "raw_rgb":
            raise ValueError(f"Kiểu tiền xử lý không được hỗ trợ: {spec.preprocessing}")

        return np.expand_dims(array, axis=0)

    def _as_probability_vector(self, raw_prediction) -> np.ndarray:
        vector = np.asarray(raw_prediction, dtype=np.float32)
        if vector.ndim == 2:
            vector = vector[0]
        vector = vector.reshape(-1)

        if vector.size < len(GTSRB_OUTPUT_CLASS_IDS):
            raise ValueError(f"Model chỉ trả {vector.size} lớp, cần {len(GTSRB_OUTPUT_CLASS_IDS)} lớp GTSRB.")

        vector = vector[: len(GTSRB_OUTPUT_CLASS_IDS)]
        total = float(np.sum(vector))
        if np.any(vector < 0) or total <= 0 or not 0.80 <= total <= 1.20:
            shifted = vector - np.max(vector)
            exp_values = np.exp(shifted)
            vector = exp_values / np.sum(exp_values)

        return vector

    def _top_predictions(self, probabilities: np.ndarray) -> List[Dict[str, object]]:
        order = np.argsort(probabilities)[::-1][:TOP_K]
        predictions: List[Dict[str, object]] = []

        for rank, output_index in enumerate(order, start=1):
            class_id = GTSRB_OUTPUT_CLASS_IDS[int(output_index)]
            metadata = GTSRB_LABELS[class_id]
            confidence = float(probabilities[int(output_index)] * 100.0)
            predictions.append(
                {
                    "rank": rank,
                    "output_index": int(output_index),
                    "class_id": class_id,
                    "label": metadata["label"],
                    "category": metadata["category"],
                    "description": metadata["description"],
                    "confidence": round(confidence, 2),
                    "image_url": self._gtsrb_reference_image_url(class_id),
                }
            )

        return predictions

    def _build_summary(
        self,
        successful: Sequence[Dict[str, object]],
        all_results: Sequence[Dict[str, object]],
        best_template: Optional[Dict[str, object]],
    ) -> str:
        highlights = []
        if best_template and best_template.get("is_reliable"):
            highlights.append(
                f"Kết quả chính 203 biển: {best_template['display_code']} - {best_template['label']} ({best_template['confidence']}%)"
            )

        if not successful:
            if highlights:
                return " | ".join(highlights)
            errors = [str(item.get("error") or "") for item in all_results if item.get("error")]
            return errors[0] if errors else "Chưa model nào trả được kết quả."

        fused_summary_added = False
        for item in successful:
            primary = item.get("primary_result") or {}
            if primary.get("source") == "gtsrb_fused":
                if not fused_summary_added:
                    highlights.append(f"Kết quả kết hợp GTSRB: {primary.get('label')} ({primary.get('confidence')}%)")
                    fused_summary_added = True
                continue

            if primary.get("source") == "gtsrb":
                label = primary.get("label")
                confidence = primary.get("confidence")
                if label is not None and confidence is not None:
                    highlights.append(f"{item['name']} GTSRB: {label} ({confidence}%)")
                continue

            prediction = item.get("top_prediction") or {}
            label = prediction.get("label")
            confidence = prediction.get("confidence")
            if label is not None and confidence is not None:
                highlights.append(f"{item['name']} GTSRB tham khảo: {label} ({confidence}%)")

        if best_template and not best_template.get("is_reliable") and not fused_summary_added:
            highlights.append(
                f"Ứng viên 203 gần nhất: {best_template['display_code']} - {best_template['label']} ({best_template['confidence']}%)"
            )

        return " | ".join(highlights)

    def _decode_image_bytes(self, payload: bytes) -> np.ndarray:
        if not payload:
            raise ImageSourceError("Dữ liệu ảnh rỗng hoặc không hợp lệ.")

        array = np.frombuffer(payload, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ImageSourceError("Không giải mã được ảnh. Hãy dùng JPG, PNG, WEBP hoặc BMP.")

        if image.ndim == 3 and image.shape[2] == 4:
            alpha = image[:, :, 3:4].astype(np.float32) / 255.0
            bgr = image[:, :, :3].astype(np.float32)
            white = np.full_like(bgr, 255.0)
            image = np.clip(bgr * alpha + white * (1.0 - alpha), 0, 255).astype(np.uint8)
        elif image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] > 3:
            image = image[:, :, :3]

        return image

    def _prepare_display_image(self, image: np.ndarray) -> np.ndarray:
        prepared = image.copy()
        height, width = prepared.shape[:2]
        max_dimension = max(height, width)

        if max_dimension > MAX_DISPLAY_DIMENSION:
            scale = MAX_DISPLAY_DIMENSION / float(max_dimension)
            prepared = cv2.resize(
                prepared,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        return prepared

    def _friendly_error(self, exc: Exception) -> str:
        message = str(exc).strip()
        if not message:
            return "Không thể chạy model."
        return message
