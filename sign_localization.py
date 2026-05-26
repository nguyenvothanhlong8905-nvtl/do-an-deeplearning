from __future__ import annotations

import re
from typing import Dict


DESCRIPTION_VI: Dict[str, str] = {
    "4-way junction.": "Đường giao nhau",
    "Accident-prone area.": "Đoạn đường hay xảy ra tai nạn",
    "Actual clearance height.": "Chiều cao thực tế",
    "Alternative route where a turn is prohibited.": "Lối đi thay thế nơi cấm rẽ",
    "Arch bridge.": "Cầu vồng",
    "Axle weight limit (no vehicles over 7 tonnes in weight per axle).": "Hạn chế tải trọng trục xe 7 tấn",
    "Bicycle crossing.": "Chỗ xe đạp cắt ngang",
    "Boundary sign for external roads.": "Chỉ dẫn địa giới ngoài đô thị",
    "Boundary sign.": "Biển địa giới",
    "Bridge information.": "Tên cầu",
    "Bus stop / station.": "Bến xe buýt",
    "Car wash.": "Nơi rửa xe",
    "Cattle.": "Gia súc",
    "Checkpoint.": "Trạm kiểm tra",
    "Children.": "Trẻ em",
    "Construction.": "Công trường",
    "Countdown beacon of the distance to a railway level crossing ahead.": "Cọc đếm ngược khoảng cách đến chỗ giao nhau đường sắt",
    "Crosswinds.": "Gió ngang",
    "Curve to the left with a danger of vehicle rollover.": "Chỗ ngoặt nguy hiểm bên trái, dễ lật xe",
    "Curve to the left.": "Chỗ ngoặt nguy hiểm vòng bên trái",
    "Curve to the right with a danger of vehicle rollover.": "Chỗ ngoặt nguy hiểm bên phải, dễ lật xe",
    "Curve to the right.": "Chỗ ngoặt nguy hiểm vòng bên phải",
    "Dangerous cliff.": "Vực sâu nguy hiểm",
    "Dangerous shoulder.": "Lề đường nguy hiểm",
    "Dead end.": "Đường cụt",
    "Distance to a construction site ahead.": "Khoảng cách đến công trường phía trước",
    "Don't honk the horn.": "Cấm bóp còi",
    "Dual carriageway.": "Bắt đầu đường đôi",
    "Embankment along the left side of the road.": "Kè vực sâu bên trái",
    "Embankment along the right side of the road.": "Kè vực sâu bên phải",
    "End of a built-up area.": "Hết khu đông dân cư",
    "End of all previously signed prohibitions.": "Hết tất cả các lệnh cấm",
    "End of different speed limits and vehicle classes allowed per lane.": "Hết tốc độ tối đa theo làn và loại xe theo làn",
    "End of different speed limits per lane.": "Hết tốc độ tối đa theo làn",
    "End of dual carriageway.": "Hết đường đôi",
    "End of the minimum speed limit.": "Hết tốc độ tối thiểu",
    "End of the priority road.": "Hết đoạn đường ưu tiên",
    "End of tunnel.": "Hết đường hầm",
    "Expressway ahead.": "Đường cao tốc phía trước",
    "Falling rocks.": "Đá lở",
    "Ferry.": "Bến phà",
    "Ford susceptible to flash flooding.": "Chỗ ngầm có thể ngập nước đột ngột",
    "Ford.": "Đường ngầm",
    "Give way to oncoming traffic.": "Nhường đường cho xe ngược chiều",
    "Give way.": "Giao nhau với đường ưu tiên",
    "Height limit (no vehicles over 3.5 metres in height).": "Hạn chế chiều cao 3,5 m",
    "Historical site.": "Di tích lịch sử",
    "Keep left.": "Hướng phải đi bên trái chướng ngại vật",
    "Keep right.": "Hướng phải đi bên phải chướng ngại vật",
    "Length limit (no vehicles over 14 metres in combined length when pulling a trailer or semi-trailer).": "Hạn chế chiều dài đối với xe kéo moóc 14 m",
    "Length limit (no vehicles over 9 metres in length).": "Hạn chế chiều dài ô tô 9 m",
    "Loose chippings.": "Đá văng bắn",
    "Low-flying aircraft.": "Máy bay bay thấp",
    "Market.": "Chợ",
    "May pass on the left or right side.": "Được đi vòng chướng ngại vật cả hai bên",
    "Minimum distance to be maintained between your vehicle and the vehicle in front.": "Cự ly tối thiểu giữa hai xe",
    "Minimum speed limit.": "Tốc độ tối thiểu cho phép",
    "Narrow bridge.": "Cầu hẹp",
    "Night-time speed limit.": "Hạn chế tốc độ ban đêm",
    "No U-turn for motor vehicles.": "Cấm ô tô quay đầu",
    "No U-turn to the left.": "Cấm quay xe bên trái",
    "No U-turn to the right.": "Cấm quay xe bên phải",
    "No agricultural vehicles or similar vehicles.": "Cấm xe công nông và xe tương tự",
    "No animal-drawn vehicles.": "Cấm xe súc vật kéo",
    "No bicycle couriers.": "Cấm xe thồ",
    "No bicycles.": "Cấm xe đạp",
    "No buses or trucks.": "Cấm ô tô khách và ô tô tải",
    "No buses.": "Cấm ô tô khách",
    "No entry.": "Cấm đi ngược chiều",
    "No hand-carts.": "Cấm xe đẩy tay",
    "No left or right turn.": "Cấm rẽ trái và phải",
    "No left turn for cars.": "Cấm ô tô rẽ trái",
    "No left turn or U-turn for motor vehicles.": "Cấm ô tô rẽ trái và quay đầu",
    "No left turn or U-turn.": "Cấm rẽ trái và quay đầu",
    "No left turn.": "Cấm rẽ trái",
    "No mopeds.": "Cấm xe gắn máy",
    "No motor tricycles.": "Cấm xe ba bánh máy",
    "No motor vehicles except for 2-wheeled motorcycles without sidecar.": "Cấm ô tô",
    "No motor vehicles.": "Cấm ô tô và mô tô",
    "No motorcycles with side-car.": "Cấm mô tô ba bánh",
    "No motorcycles.": "Cấm mô tô",
    "No parking on even-numbered days.": "Cấm đỗ xe ngày chẵn",
    "No parking on odd-numbered days.": "Cấm đỗ xe ngày lẻ",
    "No parking.": "Cấm đỗ xe",
    "No pedal tricycles.": "Cấm xe xích lô",
    "No pedestrians.": "Cấm người đi bộ",
    "No proceeding straight ahead or left turn.": "Cấm đi thẳng và rẽ trái",
    "No proceeding straight ahead or right turn.": "Cấm đi thẳng và rẽ phải",
    "No right turn for cars.": "Cấm ô tô rẽ phải",
    "No right turn or U-turn for motor vehicles.": "Cấm ô tô rẽ phải và quay đầu",
    "No right turn or U-turn.": "Cấm rẽ phải và quay đầu",
    "No right turn.": "Cấm rẽ phải",
    "No semi-trailers.": "Cấm sơ-mi rơ-moóc",
    "No stopping or parking.": "Cấm dừng và đỗ xe",
    "No straight ahead.": "Cấm đi thẳng",
    "No taxis.": "Cấm xe taxi",
    "No thoroughfare.": "Đường cấm",
    "No tractors.": "Cấm máy kéo",
    "No trailers.": "Cấm ô tô kéo moóc",
    "No trucks over 2.5 tonnes.": "Cấm xe tải trên 2,5 tấn",
    "No trucks.": "Cấm xe tải",
    "No vehicles carrying dangerous goods.": "Cấm xe chở hàng nguy hiểm",
    "One way street with a contraflow lane for buses.": "Đường một chiều có làn xe buýt đi ngược chiều",
    "One way street.": "Đường một chiều",
    "Opening bridge.": "Cầu mở",
    "Other danger.": "Nguy hiểm khác",
    "Overhead electrical cables.": "Đường dây điện phía trước",
    "Overpass route.": "Lối đi ở những chỗ cấm rẽ",
    "Parking sign with a diagram of how to position your vehicle.": "Nơi đỗ xe theo cách đỗ chỉ dẫn",
    "Parking.": "Nơi đỗ xe",
    "Pedestrian crossing ahead.": "Chỗ người đi bộ cắt ngang phía trước",
    "Pedestrian crossing.": "Đường dành cho người đi bộ",
    "Priority over oncoming traffic.": "Được ưu tiên qua đường hẹp",
    "Priority road.": "Bắt đầu đường ưu tiên",
    "Proceed straight ahead only.": "Các xe chỉ được đi thẳng",
    "Quay or embankment.": "Bờ sông hoặc bến cảng",
    "Railway level crossing (with 2 or more tracks).": "Giao nhau với đường sắt có từ 2 đường ray trở lên",
    "Railway level crossing ahead that does not have any automatic gates or other barriers.": "Giao nhau với đường sắt không có rào chắn phía trước",
    "Railway level crossing ahead that has automatic gates or other barriers.": "Giao nhau với đường sắt có rào chắn phía trước",
    "Railway level crossing.": "Giao cắt đường sắt",
    "Repair shop.": "Trạm sửa chữa",
    "Road / lane reserved for cars and motorcycles.": "Đường dành cho ô tô và mô tô",
    "Road / lane reserved for cars.": "Đường dành cho ô tô",
    "Road / lane reserved for motorcycles.": "Đường dành cho mô tô",
    "Road junction with priority.": "Giao nhau với đường không ưu tiên",
    "Road narrows ahead on both sides.": "Đường bị hẹp cả hai bên",
    "Road narrows ahead on the left side.": "Đường bị hẹp bên trái",
    "Road narrows ahead on the right side.": "Đường bị hẹp bên phải",
    "Roundabout.": "Nơi giao nhau chạy theo vòng xuyến",
    "Section of road ahead is under construction.": "Đoạn đường đang thi công",
    "Series of curves, the first curve to the left.": "Nhiều chỗ ngoặt nguy hiểm liên tiếp, vòng đầu bên trái",
    "Series of curves, the first curve to the right.": "Nhiều chỗ ngoặt nguy hiểm liên tiếp, vòng đầu bên phải",
    "Side road junction on the left.": "Đường nhánh bên trái",
    "Side road junction on the right.": "Đường nhánh bên phải",
    "Slippery road.": "Đường trơn",
    "Slow.": "Đi chậm",
    "Speed bump.": "Gờ giảm tốc",
    "Speed limits and vehicle classes allowed per lane.": "Tốc độ và loại xe cho phép theo làn",
    "Start of a built-up area.": "Bắt đầu khu đông dân cư",
    "Start of tunnel.": "Bắt đầu đường hầm",
    "Steep ascent.": "Dốc lên nguy hiểm",
    "Steep descent.": "Dốc xuống nguy hiểm",
    "Stop.": "Dừng lại",
    "T-junction.": "Đường giao nhau hình chữ T",
    "Telephone.": "Điện thoại",
    "Temporary bridge.": "Cầu tạm",
    "This sign is placed on vehicles pulling a trailer.": "Biển đặt trên xe kéo moóc",
    "Traffic congestion.": "Ùn tắc giao thông",
    "Traffic obstruction ahead - may pass on either side.": "Chướng ngại vật phía trước, được đi cả hai bên",
    "Traffic obstruction ahead - pass on the left.": "Chướng ngại vật phía trước, đi bên trái",
    "Traffic obstruction ahead - pass on the right.": "Chướng ngại vật phía trước, đi bên phải",
    "Traffic police station.": "Trạm cảnh sát giao thông",
    "Traffic signals.": "Giao nhau có tín hiệu đèn",
    "Tram station.": "Bến xe điện",
    "Tramway crossing.": "Giao nhau với đường tàu điện",
    "Truck station.": "Trạm dừng xe tải",
    "Tunnel.": "Đường hầm",
    "Turn left only.": "Các xe chỉ được rẽ trái",
    "Turn left or right only.": "Các xe chỉ được rẽ trái hoặc phải",
    "Turn right only.": "Các xe chỉ được rẽ phải",
    "Turning area.": "Chỗ quay xe",
    "Two-way traffic crossing a one-way road.": "Đường hai chiều cắt đường một chiều",
    "Two-way traffic.": "Đường hai chiều",
    "U-turn permitted.": "Chỗ quay xe",
    "Underpass.": "Cửa chui",
    "Uneven or rough road surface.": "Đường không bằng phẳng",
    "Walking path.": "Đường dành cho người đi bộ",
    "Watch out for the pulled over car ahead.": "Chú ý xe đỗ bên đường phía trước",
    "Weak road.": "Đường yếu",
    "Weight limit (no vehicles over 10 tonnes in weight).": "Hạn chế trọng lượng xe 10 tấn",
    "Width limit (no vehicles over 3.2 metres in width).": "Hạn chế chiều rộng 3,2 m",
    "Wild animals crossing.": "Thú rừng vượt qua đường",
    "Y-junction.": "Đường giao nhau hình chữ Y",
}


def clean_english_name(value: str) -> str:
    return " ".join((value or "").strip().split())


def sign_display_code(sign_id: str) -> str:
    match = re.search(r"\d", sign_id or "")
    if not match:
        return sign_id or ""
    return (sign_id or "")[match.start() :]


def localized_sign_name(english_name: str, sign_id: str) -> str:
    clean_name = clean_english_name(english_name)
    if clean_name in DESCRIPTION_VI:
        return DESCRIPTION_VI[clean_name]
    if clean_name.endswith("."):
        clean_name = clean_name[:-1]
    return clean_name or f"Biển {sign_display_code(sign_id)}"


def build_sign_description(category: str, sign_id: str, english_name: str) -> str:
    display_code = sign_display_code(sign_id)
    localized_name = localized_sign_name(english_name, sign_id)
    clean_name = clean_english_name(english_name).rstrip(".")
    if clean_name and clean_name != localized_name:
        return f"Biển số {display_code} thuộc nhóm {category.lower()}. Tên đối chiếu: {localized_name} ({clean_name})."
    return f"Biển số {display_code} thuộc nhóm {category.lower()}. Tên đối chiếu: {localized_name}."


def build_search_text(category: str, sign_id: str, english_name: str) -> str:
    parts = [
        sign_id,
        sign_display_code(sign_id),
        category,
        localized_sign_name(english_name, sign_id),
        clean_english_name(english_name).rstrip("."),
    ]
    return " | ".join(part for part in parts if part)


def build_sign_purpose(category: str, sign_id: str, english_name: str) -> str:
    name = localized_sign_name(english_name, sign_id)
    english = clean_english_name(english_name).rstrip(".").lower()
    category_lower = (category or "").lower()

    if english.startswith("no "):
        return f"Dung de cam luu thong theo noi dung bien: {name.lower()}."
    if "limit" in english:
        return f"Dung de gioi han theo quy dinh tren bien: {name.lower()}."
    if "warning" in category_lower or "canh bao" in category_lower:
        return f"Dung de canh bao nguy hiem, chu y tinh huong: {name.lower()}."
    if "hieu lenh" in category_lower:
        return f"Dung de bat buoc nguoi tham gia giao thong thuc hien huong di/chuyen dong: {name.lower()}."
    if "chi dan" in category_lower:
        return f"Dung de chi dan huong di hoac khu vuc chuc nang: {name.lower()}."
    return f"Dung de bao hieu giao thong theo noi dung: {name.lower()}."
