"""
light_text_annotator_gui.py

Tkinter GUI for Phase-1 light text-region annotation.

This module is a graphical front-end for light_text_annotator.py. It keeps
the same JSON/CSV output format and uses a background worker for image loading
so the UI stays responsive while browsing large invoice scans.

فارسی:
    این ماژول رابط گرافیکی ابزار برچسب‌گذاری سبک فاز یک است. خواندن تصویر در
    نخ پس‌زمینه انجام می‌شود تا رابط هنگام مرور فاکتورهای بزرگ پاسخ‌گو بماند.
    CSV/JSON منبع وضعیت برچسب‌ها هستند و درخواست بازبینی پرسپکتیو فقط با اقدام
    صریح کاربر برای تصویر جاری ثبت می‌شود؛ هیچ پنجرهٔ خودکاری برای همهٔ تصاویر
    Mobile باز نمی‌شود و تصاویر Scan بدون فایل موقت استفاده می‌شوند.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import cv2

from light_text_annotator import (
    ANNOTATION_JSON,
    DEFAULT_DISPLAY_MAX_HEIGHT,
    DEFAULT_DISPLAY_MAX_WIDTH,
    DEFAULT_SAMPLE_RATIO,
    OUTPUT_ANNOTATION_DIR,
    RAW_FOLDER,
    box_to_json,
    prepare_items,
    read_image_unicode,
    save_annotations,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IDE_AUTO_USE_EXISTING_SELECTION = True
IDE_DEFAULT_SELECTION_JSON = os.path.join(
    OUTPUT_ANNOTATION_DIR,
    ANNOTATION_JSON
)
IDE_LABELING_OUTPUT_DIR = "annotations_labeling"


class TextRegionAnnotationGUI:
    """Provide the responsive Tkinter interface for text-region annotation.

    فارسی: رابط پاسخ‌گوی Tkinter برای برچسب‌گذاری ناحیه‌های متن را فراهم می‌کند.
    """
    def __init__(
            self,
            root,
            items,
            raw_folder,
            output_dir,
            sample_ratio,
            seed,
            display_max_width,
            display_max_height,
            initial_zoom,
            append_existing=False,
            perspective_review_request=None
    ):
        """Initialize the instance and its workflow state.

        فارسی: نمونه و وضعیت موردنیاز گردش‌کار را مقداردهی اولیه می‌کند.
        """
        self.root = root
        self.items = items
        self.raw_folder = raw_folder
        self.output_dir = output_dir
        self.sample_ratio = sample_ratio
        self.seed = seed
        self.display_max_width = display_max_width
        self.display_max_height = display_max_height
        self.fit_to_window = initial_zoom == "fit"
        self.append_existing = append_existing
        self.perspective_review_request = perspective_review_request

        self.executor = ThreadPoolExecutor(max_workers=2)
        self.current_index = 0
        self.current_item = None
        self.current_image = None
        self.display_scale = 1.0
        self.photo_image = None
        self.image_load_future = None
        self.loading_index = None
        self.drag_start = None
        self.preview_rect = None
        self.box_canvas_ids = []

        self.root.title("Phase-1 Light Text Region Annotator")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.create_widgets()
        self.bind_shortcuts()

        if self.items:
            self.load_image_async(0)
        else:
            self.set_status("No images selected for annotation.")

    def create_widgets(self):
        """Create widgets for this workflow.

        فارسی: عملیات ساخت «widgets» را در این گردش‌کار انجام می‌دهد.
        """
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        main = ttk.Frame(self.root)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        canvas_frame = ttk.Frame(main)
        canvas_frame.grid(row=0, column=0, sticky="nsew")
        canvas_frame.columnconfigure(0, weight=1)
        canvas_frame.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            canvas_frame,
            bg="#202020",
            highlightthickness=0,
            xscrollincrement=1,
            yscrollincrement=1
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")

        x_scroll = ttk.Scrollbar(
            canvas_frame,
            orient="horizontal",
            command=self.canvas.xview
        )
        y_scroll = ttk.Scrollbar(
            canvas_frame,
            orient="vertical",
            command=self.canvas.yview
        )
        x_scroll.grid(row=1, column=0, sticky="ew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(
            xscrollcommand=x_scroll.set,
            yscrollcommand=y_scroll.set
        )

        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        self.canvas.bind("<Configure>", self.on_canvas_resize)
        self.canvas.bind("<MouseWheel>", self.on_mouse_wheel)

        side = ttk.Frame(main, padding=10)
        side.grid(row=0, column=1, sticky="ns")
        side.columnconfigure(0, weight=1)

        self.progress_label = ttk.Label(side, text="0/0")
        self.progress_label.grid(row=0, column=0, sticky="ew")

        self.path_label = ttk.Label(
            side,
            text="",
            wraplength=320
        )
        self.path_label.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        self.dimension_label = ttk.Label(side, text="")
        self.dimension_label.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        self.status_label = ttk.Label(side, text="")
        self.status_label.grid(row=3, column=0, sticky="ew", pady=(8, 0))

        ttk.Separator(side).grid(
            row=4,
            column=0,
            sticky="ew",
            pady=10
        )

        ttk.Label(side, text="Boxes").grid(row=5, column=0, sticky="w")
        self.box_list = tk.Listbox(side, height=10, width=44)
        self.box_list.grid(row=6, column=0, sticky="ew", pady=(4, 8))

        button_grid = ttk.Frame(side)
        button_grid.grid(row=7, column=0, sticky="ew")

        buttons = [
            ("Previous", self.previous_image),
            ("Next", self.next_image),
            ("Save", self.save),
            ("Undo", self.undo_box),
            ("Clear", self.clear_boxes),
            ("Delete Labels", self.delete_saved_labels),
            ("Review Perspective", self.request_perspective_review),
            ("Skip", self.skip_image),
            ("Reject", self.reject_image),
            ("Fit", self.fit_image),
            ("100%", self.actual_size),
            ("Zoom +", lambda: self.zoom_by(1.25)),
            ("Zoom -", lambda: self.zoom_by(0.8)),
        ]

        for index, (label, command) in enumerate(buttons):
            row = index // 2
            column = index % 2
            ttk.Button(
                button_grid,
                text=label,
                command=command
            ).grid(
                row=row,
                column=column,
                sticky="ew",
                padx=2,
                pady=2
            )

        button_grid.columnconfigure(0, weight=1)
        button_grid.columnconfigure(1, weight=1)

        ttk.Separator(side).grid(
            row=8,
            column=0,
            sticky="ew",
            pady=10
        )

        self.summary_label = ttk.Label(
            side,
            text="",
            wraplength=320
        )
        self.summary_label.grid(row=9, column=0, sticky="ew")

        self.help_label = ttk.Label(
            side,
            text=(
                "Shortcuts: drag=box, Ctrl+S=save, Right/Left=next/prev, "
                "Ctrl+MouseWheel=zoom, Ctrl+0=100%, Ctrl+F=fit, "
                "U=undo, C=clear, Ctrl+Delete=delete saved labels, "
                "P=review perspective, K=skip, R=reject, Esc=save and exit"
            ),
            wraplength=320
        )
        self.help_label.grid(row=10, column=0, sticky="ew", pady=(10, 0))

    def bind_shortcuts(self):
        """Handle bind shortcuts for this workflow.

        فارسی: عملیات «bind shortcuts» را در این گردش‌کار انجام می‌دهد.
        """
        self.root.bind("<Control-s>", lambda event: self.save())
        self.root.bind("<Right>", lambda event: self.next_image())
        self.root.bind("<Left>", lambda event: self.previous_image())
        self.root.bind("u", lambda event: self.undo_box())
        self.root.bind("U", lambda event: self.undo_box())
        self.root.bind("c", lambda event: self.clear_boxes())
        self.root.bind("C", lambda event: self.clear_boxes())
        self.root.bind("<Control-Delete>", lambda event: self.delete_saved_labels())
        self.root.bind("p", lambda event: self.request_perspective_review())
        self.root.bind("P", lambda event: self.request_perspective_review())
        self.root.bind("k", lambda event: self.skip_image())
        self.root.bind("K", lambda event: self.skip_image())
        self.root.bind("r", lambda event: self.reject_image())
        self.root.bind("R", lambda event: self.reject_image())
        self.root.bind("<Control-plus>", lambda event: self.zoom_by(1.25))
        self.root.bind("<Control-equal>", lambda event: self.zoom_by(1.25))
        self.root.bind("<Control-minus>", lambda event: self.zoom_by(0.8))
        self.root.bind("<Control-0>", lambda event: self.actual_size())
        self.root.bind("<Control-f>", lambda event: self.fit_image())
        self.root.bind("<Control-F>", lambda event: self.fit_image())
        self.root.bind("<Escape>", lambda event: self.on_close())

    def image_path(self, item):
        """Return the source path for the current annotation item.

        فارسی: مسیر منبع تصویر جاری را برمی‌گرداند.
        """
        explicit_path = item.get("image_path")
        if explicit_path:
            return explicit_path
        return os.path.join(
            self.raw_folder,
            item["relative_path"]
        )

    def set_status(self, text):
        """Set status for this workflow.

        فارسی: عملیات تنظیم «status» را در این گردش‌کار انجام می‌دهد.
        """
        self.status_label.config(text=text)

    def update_summary(self):
        """Update summary for this workflow.

        فارسی: عملیات به‌روزرسانی «summary» را در این گردش‌کار انجام می‌دهد.
        """
        status_counts = {}
        total_boxes = 0

        for item in self.items:
            status = item.get("status", "unlabeled")
            status_counts[status] = status_counts.get(status, 0) + 1
            total_boxes += len(item.get("boxes", []))

        self.summary_label.config(
            text=(
                f"Selected: {len(self.items)}\n"
                f"Annotated: {status_counts.get('annotated', 0)}\n"
                f"Skipped: {status_counts.get('skipped', 0)}\n"
                f"Rejected: {status_counts.get('rejected', 0)}\n"
                f"Total boxes: {total_boxes}"
            )
        )

    def load_image_async(self, index):
        """Load image async for this workflow.

        فارسی: عملیات بارگذاری «image async» را در این گردش‌کار انجام می‌دهد.
        """
        if index < 0 or index >= len(self.items):
            return

        self.save()
        self.current_index = index
        self.loading_index = index
        self.current_item = self.items[index]
        self.current_image = None
        self.canvas.delete("all")
        self.set_status("Loading image...")
        self.update_info_panel()

        image_path = self.image_path(self.current_item)
        self.image_load_future = self.executor.submit(
            read_image_unicode,
            image_path
        )
        self.root.after(50, self.check_image_load)

    def check_image_load(self):
        """Handle check image load for this workflow.

        فارسی: عملیات «check image load» را در این گردش‌کار انجام می‌دهد.
        """
        if self.image_load_future is None:
            return

        if not self.image_load_future.done():
            self.root.after(50, self.check_image_load)
            return

        image = self.image_load_future.result()
        self.image_load_future = None

        if self.loading_index != self.current_index:
            return

        if image is None:
            self.current_item["status"] = "rejected"
            self.current_item["notes"] = "unreadable_image"
            self.set_status("Image is unreadable.")
            self.save()
            return

        self.current_image = image
        height, width = image.shape[:2]
        self.current_item["width"] = width
        self.current_item["height"] = height
        self.set_status("Ready")
        self.render_image()
        self.update_info_panel()

    def on_canvas_resize(self, event):
        """Handle the event for canvas resize for this workflow.

        فارسی: عملیات مدیریت رویداد «canvas resize» را در این گردش‌کار انجام می‌دهد.
        """
        del event

        if self.current_image is not None and self.fit_to_window:
            self.render_image()

    def get_canvas_fit_size(self):
        """Return canvas fit size for this workflow.

        فارسی: عملیات دریافت «canvas fit size» را در این گردش‌کار انجام می‌دهد.
        """
        canvas_width = max(
            100,
            min(self.canvas.winfo_width(), self.display_max_width)
        )
        canvas_height = max(
            100,
            min(self.canvas.winfo_height(), self.display_max_height)
        )

        return canvas_width, canvas_height

    def calculate_fit_scale(self):
        """Calculate fit scale for this workflow.

        فارسی: عملیات محاسبه «fit scale» را در این گردش‌کار انجام می‌دهد.
        """
        if self.current_image is None:
            return 1.0

        image_height, image_width = self.current_image.shape[:2]
        canvas_width, canvas_height = self.get_canvas_fit_size()

        return min(
            canvas_width / max(image_width, 1),
            canvas_height / max(image_height, 1),
            1.0
        )

    def render_image(self):
        """Render image for this workflow.

        فارسی: عملیات رندر «image» را در این گردش‌کار انجام می‌دهد.
        """
        if self.current_image is None:
            return

        image_height, image_width = self.current_image.shape[:2]

        if self.fit_to_window:
            self.display_scale = self.calculate_fit_scale()

        display_width = max(1, int(round(image_width * self.display_scale)))
        display_height = max(1, int(round(image_height * self.display_scale)))

        if abs(self.display_scale - 1.0) < 0.001:
            display_image = self.current_image
        else:
            interpolation = (
                cv2.INTER_AREA
                if self.display_scale < 1.0
                else cv2.INTER_CUBIC
            )
            display_image = cv2.resize(
                self.current_image,
                (display_width, display_height),
                interpolation=interpolation
            )

        success, buffer = cv2.imencode(".png", display_image)

        if not success:
            messagebox.showerror("Error", "Could not render image.")
            return

        data = base64.b64encode(buffer).decode("ascii")
        self.photo_image = tk.PhotoImage(data=data)

        self.canvas.delete("all")
        self.canvas.create_image(
            0,
            0,
            anchor="nw",
            image=self.photo_image,
            tags=("image",)
        )
        self.canvas.config(
            scrollregion=(0, 0, display_width, display_height)
        )
        self.draw_boxes()
        self.update_info_panel()

    def actual_size(self):
        """Handle actual size for this workflow.

        فارسی: عملیات «actual size» را در این گردش‌کار انجام می‌دهد.
        """
        if self.current_image is None:
            return

        self.fit_to_window = False
        self.display_scale = 1.0
        self.render_image()

    def fit_image(self):
        """Handle fit image for this workflow.

        فارسی: عملیات «fit image» را در این گردش‌کار انجام می‌دهد.
        """
        if self.current_image is None:
            return

        self.fit_to_window = True
        self.display_scale = self.calculate_fit_scale()
        self.render_image()

    def zoom_by(self, factor):
        """Handle zoom by for this workflow.

        فارسی: عملیات «zoom by» را در این گردش‌کار انجام می‌دهد.
        """
        if self.current_image is None:
            return

        old_scale = self.display_scale
        center_x = self.canvas.canvasx(self.canvas.winfo_width() / 2)
        center_y = self.canvas.canvasy(self.canvas.winfo_height() / 2)
        original_center_x = center_x / max(old_scale, 0.001)
        original_center_y = center_y / max(old_scale, 0.001)

        self.fit_to_window = False
        self.display_scale = min(
            4.0,
            max(0.1, self.display_scale * factor)
        )
        self.render_image()
        self.center_canvas_on_original_point(
            original_center_x,
            original_center_y
        )

    def center_canvas_on_original_point(self, original_x, original_y):
        """Handle center canvas on original point for this workflow.

        فارسی: عملیات «center canvas on original point» را در این گردش‌کار انجام می‌دهد.
        """
        if self.current_image is None:
            return

        image_height, image_width = self.current_image.shape[:2]
        display_width = max(1, int(round(image_width * self.display_scale)))
        display_height = max(1, int(round(image_height * self.display_scale)))
        target_x = original_x * self.display_scale
        target_y = original_y * self.display_scale

        x_fraction = (
            target_x - (self.canvas.winfo_width() / 2)
        ) / display_width
        y_fraction = (
            target_y - (self.canvas.winfo_height() / 2)
        ) / display_height

        self.canvas.xview_moveto(min(1.0, max(0.0, x_fraction)))
        self.canvas.yview_moveto(min(1.0, max(0.0, y_fraction)))

    def on_mouse_wheel(self, event):
        """Handle the event for mouse wheel for this workflow.

        فارسی: عملیات مدیریت رویداد «mouse wheel» را در این گردش‌کار انجام می‌دهد.
        """
        if event.state & 0x0004:
            if event.delta > 0:
                self.zoom_by(1.25)
            else:
                self.zoom_by(0.8)

            return "break"

        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        return "break"

    def draw_boxes(self):
        """Draw boxes for this workflow.

        فارسی: عملیات ترسیم «boxes» را در این گردش‌کار انجام می‌دهد.
        """
        self.box_canvas_ids = []

        if not self.current_item:
            return

        for index, box in enumerate(self.current_item.get("boxes", []), 1):
            x = box["x"] * self.display_scale
            y = box["y"] * self.display_scale
            w = box["width"] * self.display_scale
            h = box["height"] * self.display_scale

            rect_id = self.canvas.create_rectangle(
                x,
                y,
                x + w,
                y + h,
                outline="#00ff66",
                width=2,
                tags=("box",)
            )
            text_id = self.canvas.create_text(
                x + 4,
                y + 12,
                text=str(index),
                fill="#00ff66",
                anchor="w",
                tags=("box",)
            )
            self.box_canvas_ids.extend([rect_id, text_id])

        self.refresh_box_list()

    def refresh_box_list(self):
        """Refresh box list for this workflow.

        فارسی: عملیات نوسازی «box list» را در این گردش‌کار انجام می‌دهد.
        """
        self.box_list.delete(0, tk.END)

        if not self.current_item:
            return

        for index, box in enumerate(self.current_item.get("boxes", []), 1):
            self.box_list.insert(
                tk.END,
                (
                    f"{index}: x={box['x']}, y={box['y']}, "
                    f"w={box['width']}, h={box['height']}"
                )
            )

    def update_info_panel(self):
        """Update info panel for this workflow.

        فارسی: عملیات به‌روزرسانی «info panel» را در این گردش‌کار انجام می‌دهد.
        """
        if not self.current_item:
            return

        self.progress_label.config(
            text=f"{self.current_index + 1}/{len(self.items)}"
        )
        self.path_label.config(
            text=self.current_item.get("relative_path", "")
        )
        self.dimension_label.config(
            text=(
                f"{self.current_item.get('width')} x "
                f"{self.current_item.get('height')} | "
                f"zoom: {self.display_scale * 100:.0f}% | "
                f"status: {self.current_item.get('status')}"
            )
        )
        self.refresh_box_list()
        self.update_summary()

    def canvas_to_original_box(self, x0, y0, x1, y1):
        """Handle canvas to original box for this workflow.

        فارسی: عملیات «canvas to original box» را در این گردش‌کار انجام می‌دهد.
        """
        if self.current_item is None:
            return None

        display_x = max(0, min(x0, x1))
        display_y = max(0, min(y0, y1))
        display_w = abs(x1 - x0)
        display_h = abs(y1 - y0)

        if display_w < 5 or display_h < 5:
            return None

        image_width = self.current_item.get("width")
        image_height = self.current_item.get("height")

        x = int(round(display_x / self.display_scale))
        y = int(round(display_y / self.display_scale))
        w = int(round(display_w / self.display_scale))
        h = int(round(display_h / self.display_scale))

        x = max(0, min(x, image_width - 1))
        y = max(0, min(y, image_height - 1))
        w = max(1, min(w, image_width - x))
        h = max(1, min(h, image_height - y))

        return x, y, w, h

    def on_mouse_down(self, event):
        """Handle the event for mouse down for this workflow.

        فارسی: عملیات مدیریت رویداد «mouse down» را در این گردش‌کار انجام می‌دهد.
        """
        if self.current_image is None:
            return

        self.drag_start = (
            self.canvas.canvasx(event.x),
            self.canvas.canvasy(event.y)
        )

        if self.preview_rect is not None:
            self.canvas.delete(self.preview_rect)
            self.preview_rect = None

    def on_mouse_drag(self, event):
        """Handle the event for mouse drag for this workflow.

        فارسی: عملیات مدیریت رویداد «mouse drag» را در این گردش‌کار انجام می‌دهد.
        """
        if self.drag_start is None:
            return

        x0, y0 = self.drag_start
        current_x = self.canvas.canvasx(event.x)
        current_y = self.canvas.canvasy(event.y)

        if self.preview_rect is not None:
            self.canvas.delete(self.preview_rect)

        self.preview_rect = self.canvas.create_rectangle(
            x0,
            y0,
            current_x,
            current_y,
            outline="#ffd400",
            width=2,
            dash=(4, 2)
        )

    def on_mouse_up(self, event):
        """Handle the event for mouse up for this workflow.

        فارسی: عملیات مدیریت رویداد «mouse up» را در این گردش‌کار انجام می‌دهد.
        """
        if self.drag_start is None:
            return

        x0, y0 = self.drag_start
        self.drag_start = None

        if self.preview_rect is not None:
            self.canvas.delete(self.preview_rect)
            self.preview_rect = None

        current_x = self.canvas.canvasx(event.x)
        current_y = self.canvas.canvasy(event.y)
        original_box = self.canvas_to_original_box(
            x0,
            y0,
            current_x,
            current_y
        )

        if original_box is None:
            return

        box = box_to_json(
            original_box,
            self.current_item["width"],
            self.current_item["height"]
        )
        self.current_item.setdefault("boxes", []).append(box)
        self.current_item["status"] = "annotated"
        self.render_image()
        self.update_info_panel()

    def save(self):
        """Handle save for this workflow.

        فارسی: عملیات «save» را در این گردش‌کار انجام می‌دهد.
        """
        save_annotations(
            self.items,
            self.output_dir,
            self.raw_folder,
            self.sample_ratio,
            self.seed,
            append_existing=self.append_existing
        )
        self.update_summary()

    def next_image(self):
        """Handle next image for this workflow.

        فارسی: عملیات «next image» را در این گردش‌کار انجام می‌دهد.
        """
        if self.current_index + 1 < len(self.items):
            self.load_image_async(self.current_index + 1)

    def previous_image(self):
        """Handle previous image for this workflow.

        فارسی: عملیات «previous image» را در این گردش‌کار انجام می‌دهد.
        """
        if self.current_index - 1 >= 0:
            self.load_image_async(self.current_index - 1)

    def undo_box(self):
        """Handle undo box for this workflow.

        فارسی: عملیات «undo box» را در این گردش‌کار انجام می‌دهد.
        """
        if not self.current_item:
            return

        boxes = self.current_item.get("boxes", [])

        if boxes:
            boxes.pop()

        if not boxes and self.current_item.get("status") == "annotated":
            self.current_item["status"] = "unlabeled"

        self.render_image()
        self.update_info_panel()

    def clear_boxes(self):
        """Clear boxes for this workflow.

        فارسی: عملیات پاک‌کردن «boxes» را در این گردش‌کار انجام می‌دهد.
        """
        if not self.current_item:
            return

        self.current_item["boxes"] = []
        self.current_item["status"] = "unlabeled"
        self.render_image()
        self.update_info_panel()

    def delete_saved_labels(self):
        """Delete the selected record for saved labels for this workflow.

        فارسی: عملیات حذف رکورد انتخاب‌شده «saved labels» را در این گردش‌کار انجام می‌دهد.
        """
        if not self.current_item:
            return

        box_count = len(self.current_item.get("boxes", []))
        status = self.current_item.get("status", "unlabeled")
        if box_count == 0 and status == "unlabeled":
            self.set_status("No saved labels to delete for this image.")
            return

        confirmed = messagebox.askyesno(
            "Delete labels",
            (
                "Delete all saved text-box labels for this image?\n\n"
                "This will immediately update the JSON and CSV annotation files."
            )
        )
        if not confirmed:
            return

        self.current_item["boxes"] = []
        self.current_item["status"] = "unlabeled"
        self.current_item["notes"] = ""
        self.save()
        self.render_image()
        self.update_info_panel()
        self.set_status("Saved labels deleted from JSON/CSV.")

    def request_perspective_review(self):
        """Record an explicit perspective-review request for the current image.

        فارسی: درخواست صریح بازبینی پرسپکتیو را فقط برای تصویر جاری ثبت می‌کند.
        """
        if not self.current_item:
            return
        if not self.perspective_review_request:
            messagebox.showinfo(
                "Perspective review unavailable",
                "This labeling session was not started by the perspective pipeline.",
                parent=self.root,
            )
            return

        processing_mode = self.current_item.get("processing_mode", "")
        if processing_mode == "scanner_direct":
            messagebox.showinfo(
                "Scanner image",
                "Scanner images are sent directly to text labeling without perspective correction.",
                parent=self.root,
            )
            return

        source_path = self.current_item.get("source_path")
        if not source_path:
            messagebox.showerror(
                "Source path missing",
                "The original image path is not available for perspective review.",
                parent=self.root,
            )
            return

        boxes = self.current_item.get("boxes", [])
        if boxes:
            confirmed = messagebox.askyesno(
                "Clear current text boxes",
                (
                    "Perspective review can change image coordinates.\n\n"
                    "Clear the text boxes saved for this image and continue?\n"
                    "Labels of other images will not be changed."
                ),
                parent=self.root,
            )
            if not confirmed:
                return

        self.current_item["boxes"] = []
        self.current_item["status"] = "unlabeled"
        self.current_item["notes"] = "perspective_review_requested"
        self.save()

        request_path = Path(self.perspective_review_request)
        request_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "requested_at": datetime.now().isoformat(timespec="seconds"),
            "source_path": source_path,
            "image_id": self.current_item.get("image_id"),
            "relative_path": self.current_item.get("relative_path"),
        }
        request_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=4),
            encoding="utf-8",
        )
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def skip_image(self):
        """Handle skip image for this workflow.

        فارسی: عملیات «skip image» را در این گردش‌کار انجام می‌دهد.
        """
        if not self.current_item:
            return

        self.current_item["status"] = "skipped"
        self.save()
        self.next_image()

    def reject_image(self):
        """Handle reject image for this workflow.

        فارسی: عملیات «reject image» را در این گردش‌کار انجام می‌دهد.
        """
        if not self.current_item:
            return

        self.current_item["status"] = "rejected"
        self.save()
        self.next_image()

    def on_close(self):
        """Handle the event for close for this workflow.

        فارسی: عملیات مدیریت رویداد «close» را در این گردش‌کار انجام می‌دهد.
        """
        self.save()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def apply_ide_friendly_defaults(args):
    """Make PyCharm/IDE Run work without command-line arguments.

    اگر فایل انتخاب نمونه‌ها وجود داشته باشد، GUI همان را به‌صورت خودکار
    برای لیبل‌گذاری باز می‌کند و خروجی خام/دستی را جدا ذخیره می‌کند.
    """
    if not IDE_AUTO_USE_EXISTING_SELECTION:
        return args

    if args.selection_json:
        return args

    if not os.path.exists(IDE_DEFAULT_SELECTION_JSON):
        return args

    args.selection_json = IDE_DEFAULT_SELECTION_JSON

    if args.output_dir == OUTPUT_ANNOTATION_DIR:
        args.output_dir = IDE_LABELING_OUTPUT_DIR

    return args


def parse_args():
    """Parse and validate command-line arguments.

    فارسی: آرگومان‌های خط فرمان را تجزیه و اعتبارسنجی می‌کند.
    """
    parser = argparse.ArgumentParser(
        description="Tkinter GUI for Phase-1 light text-region annotation"
    )
    parser.add_argument("--raw-folder", default=RAW_FOLDER)
    parser.add_argument("--output-dir", default=OUTPUT_ANNOTATION_DIR)
    parser.add_argument(
        "--selection-json",
        default=None,
        help=(
            "Optional existing light_text_regions.json. When set, the GUI "
            "uses that fixed image list instead of sampling again."
        )
    )
    parser.add_argument(
        "--sample-ratio",
        type=float,
        default=DEFAULT_SAMPLE_RATIO
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--display-max-width",
        type=int,
        default=DEFAULT_DISPLAY_MAX_WIDTH
    )
    parser.add_argument(
        "--display-max-height",
        type=int,
        default=DEFAULT_DISPLAY_MAX_HEIGHT
    )
    parser.add_argument(
        "--initial-zoom",
        choices=("actual", "fit"),
        default="actual",
        help="Use actual size by default for sharper scanned text"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare annotation files without opening the GUI"
    )
    parser.add_argument(
        "--append-existing",
        action="store_true",
        help="Append/update the current batch in existing annotation outputs"
    )
    parser.add_argument(
        "--perspective-review-request",
        default=None,
        help="Path used to request perspective review for the current image"
    )

    return parser.parse_args()


def main():
    """Run the command-line entry point for this program.

    فارسی: نقطهٔ ورود خط فرمان این برنامه را اجرا می‌کند.
    """
    os.chdir(BASE_DIR)
    args = apply_ide_friendly_defaults(parse_args())

    items, image_files = prepare_items(
        args.raw_folder,
        args.output_dir,
        args.sample_ratio,
        args.seed,
        args.selection_json
    )

    print(f"Found {len(image_files)} images")
    print(f"Selected {len(items)} images for light annotation")

    if not image_files:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "No images found",
            (
                "No images were found for labeling.\n\n"
                "Check raw-picture and annotations/light_text_regions.json."
            )
        )
        root.destroy()
        return

    if args.dry_run:
        paths = save_annotations(
            items,
            args.output_dir,
            args.raw_folder,
            args.sample_ratio,
            args.seed,
            append_existing=args.append_existing
        )
        print("Dry run complete.")
        print("JSON:", paths[0])
        print("CSV:", paths[1])
        print("Summary:", paths[2])
        return

    root = tk.Tk()
    root.geometry("1280x860")
    TextRegionAnnotationGUI(
        root,
        items,
        args.raw_folder,
        args.output_dir,
        args.sample_ratio,
        args.seed,
        args.display_max_width,
        args.display_max_height,
        args.initial_zoom,
        args.append_existing,
        args.perspective_review_request
    )
    root.mainloop()


if __name__ == "__main__":
    main()
