"""Presentation helpers for Section 7. The notebook supplies the prediction function."""

from base64 import b64encode
from html import escape
from io import BytesIO

from PIL import Image, ImageDraw


def _preview(image, label, pixelated=False):
    image = image.copy()
    image.thumbnail((360, 360))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = b64encode(buffer.getvalue()).decode("ascii")
    rendering = "pixelated" if pixelated else "auto"
    return f"""
    <div style="flex:1;min-width:125px;text-align:center">
      <img alt="{label}" src="data:image/png;base64,{encoded}"
           style="display:block;width:100%;height:148px;object-fit:contain;image-rendering:{rendering}">
      <div style="margin-top:8px;font-size:13px">{label}</div>
    </div>"""


def result_html(original, normalized, prediction):
    """Show the uploaded image and the 784 model features in reading order."""
    model_input = Image.fromarray(((1 - normalized.reshape(28, 28)) * 255).round().astype("uint8"))
    return f"""
    <div style="font-family:system-ui,sans-serif;border:1px solid #cadcdd;border-radius:12px;
                max-width:760px;background:white;color:#153546;padding:14px">
      <div style="display:flex;align-items:stretch;gap:14px;flex-wrap:wrap">
        {_preview(original, "Original image")}
        {_preview(model_input, "28 × 28 model input", pixelated=True)}
        <div style="flex:1;min-width:142px;background:#e4f4ef;border-radius:9px;
                    text-align:center;display:flex;flex-direction:column;justify-content:center">
          <b style="font-size:13px;color:#08675e">Predicted digit</b>
          <strong style="font: bold 74px/1.25 'Segoe UI',sans-serif;color:#075b53"
                  lang="ar">{prediction["arabic"]}</strong>
          <b style="font-size:18px">Class {prediction["digit"]}</b>
        </div>
      </div>
      <div style="margin-top:12px;padding-top:10px;border-top:1px solid #e0ebea;font-size:13px">
        RBF SVM &nbsp;·&nbsp; Won {prediction["votes"]} of 9 pairwise votes
      </div>
    </div>"""


def _recognize(predict, data):
    try:
        _, html = predict(data)
        return html
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        return f'<div role="alert" style="color:#b55826">{escape(str(exc))}</div>'


def upload_panel(predict):
    """Handle a new set of uploads, with a separate result for each image."""
    import ipywidgets as w

    upload = w.FileUpload(accept=".png,.jpg,.jpeg", multiple=True, description="Choose images",
                          icon="upload", layout=w.Layout(width="170px"))
    upload.style.button_color = "#087d74"
    upload.button_style = "success"
    clear = w.Button(description="Clear", icon="trash", layout=w.Layout(width="95px"))
    choices = w.Dropdown(description="Image", options=[], layout=w.Layout(width="95%", max_width="600px"))
    result = w.HTML()
    results = []

    def reset(_=None):
        results.clear()
        choices.options = []
        choices.layout.display = "none"
        result.value = ""
        upload.value = ()
        clear.disabled = True

    def select(change):
        if change.new is not None:
            result.value = results[change.new]

    def recognize(change):
        files = change.new
        if not files:
            return
        reset()
        result.value = "<em>Recognizing digits…</em>"
        options = []
        for i, item in enumerate(files):
            results.append(_recognize(predict, bytes(item["content"])))
            options.append((f'{i + 1} / {len(files)}   ·   {item["name"]}', i))
        choices.options = options
        choices.layout.display = "flex"
        choices.index = 0
        result.value = results[0]
        clear.disabled = False

    reset()
    upload.observe(recognize, names="value")
    choices.observe(select, names="value")
    clear.on_click(reset)
    return w.VBox([w.HBox([upload, clear]), choices, result])


def drawing_panel(predict):
    """Mirror pen strokes into a grayscale PNG and classify when a stroke ends."""
    import ipywidgets as w
    from ipycanvas import Canvas, hold_canvas

    side, width = 256, 10
    pad = Canvas(width=side, height=side, layout=w.Layout(
        width="260px", height="260px", border="2px solid #83b9af"
    ))
    clear = w.Button(description="Clear drawing", icon="eraser")
    result = w.HTML()
    image = Image.new("L", (side, side), 255)
    pen = ImageDraw.Draw(image)
    last = None

    def reset(*_):
        nonlocal last
        last = None
        image.paste(255, (0, 0, side, side))
        with hold_canvas(pad):
            pad.fill_style = "white"
            pad.fill_rect(0, 0, side, side)
            pad.fill_style = pad.stroke_style = "black"
            pad.line_width = width
            pad.line_cap = "round"
        result.value = ""

    def start(x, y):
        nonlocal last
        result.value = ""
        last = (x, y)
        radius = width / 2
        pad.fill_circle(x, y, radius)
        pen.ellipse((x-radius, y-radius, x+radius, y+radius), fill=0)

    def move(x, y):
        nonlocal last
        if last is None:
            return
        pad.stroke_line(*last, x, y)
        pen.line([last, (x, y)], fill=0, width=width)
        last = (x, y)

    def finish(*_):
        nonlocal last
        if last is None:
            return
        last = None
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        result.value = _recognize(predict, buffer.getvalue())

    pad.on_mouse_down(start)
    pad.on_mouse_move(move)
    pad.on_mouse_up(finish)
    pad.on_mouse_out(finish)
    pad.on_touch_start(lambda touches: touches and start(*touches[0]))
    pad.on_touch_move(lambda touches: touches and move(*touches[0]))
    pad.on_touch_end(finish)
    pad.on_touch_cancel(finish)
    pad.on_client_ready(reset)
    clear.on_click(reset)
    reset()
    return w.VBox([pad, clear, result])
