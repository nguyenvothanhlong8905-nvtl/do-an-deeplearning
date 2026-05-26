import os

from flask import Flask, jsonify, render_template, request, send_from_directory

from traffic_sign_core import ImageSourceError, TrafficSignService


app = Flask(__name__)
app.json.ensure_ascii = False
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
service = TrafficSignService(app.root_path)


@app.after_request
def add_no_cache_headers(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        supported_signs=service.get_supported_signs(),
        model_cards=service.get_model_cards(),
    )


@app.route("/diagnosis", methods=["GET"])
def diagnosis():
    return render_template(
        "index.html",
        supported_signs=service.get_supported_signs(),
        model_cards=service.get_model_cards(),
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        result = service.analyze_request(request, request.form.get("source_type", "upload"))
        return jsonify(result)
    except ImageSourceError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Không thể phân tích ảnh: {exc}"}), 500


@app.route("/correction-options", methods=["GET"])
def correction_options():
    return jsonify({"options": service.get_correction_options()})


@app.route("/corrections", methods=["POST"])
def corrections():
    try:
        payload = request.get_json(silent=True) or request.form
        result = service.add_user_correction(
            payload.get("sign_id", ""),
            payload.get("crop_image_url", ""),
        )
        return jsonify(result)
    except ImageSourceError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Không thể cập nhật dữ liệu học: {exc}"}), 500


@app.route("/traffic-sign-img/<path:filename>", methods=["GET"])
def traffic_sign_img(filename):
    return send_from_directory(os.path.join(app.root_path, "traffic-sign-img"), filename)


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
