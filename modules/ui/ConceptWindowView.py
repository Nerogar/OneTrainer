import fractions
import math
import threading

from modules.ui.ConceptWindowController import ConceptWindowController
from modules.util import path_util
from modules.util.enum.BalancingStrategy import BalancingStrategy
from modules.util.enum.ConceptType import ConceptType
from modules.util.ui import pyside6_components, theme
from modules.util.ui.pyside6_util import format_tooltip

from matplotlib import pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.ticker import MaxNLocator
from PIL.ImageQt import ImageQt
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class _SimplifiedLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("statMuted", True)
        font = self.font()
        font.setPointSizeF(max(8.5, font.pointSizeF() - 1.0))
        self.setFont(font)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.hide()

    def minimumSizeHint(self):
        return QSize(0, super().sizeHint().height())

    def paintEvent(self, event):
        painter = QPainter(self)
        rect = self.contentsRect()
        elided = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideMiddle, rect.width())
        self.style().drawItemText(
            painter, rect, self.alignment(), self.palette(),
            self.isEnabled(), elided, self.foregroundRole(),
        )


class NonZoomingFigureCanvas(FigureCanvasQTAgg):
    def wheelEvent(self, event):
        event.ignore()


class BaseConceptWindowView:
    def __init__(self, components):
        self.components = components
        self.bucket_fig = None

    def build_general_tab(self, frame, controller, ui_state, text_ui_state):
        # name
        self.components.label(frame, 0, 0, "Name",
                         tooltip="Name of the concept")
        self.components.entry(frame, 0, 1, ui_state, "name")

        # enabled
        self.components.label(frame, 1, 0, "Enabled",
                         tooltip="Enable or disable this concept")
        self.components.switch(frame, 1, 1, ui_state, "enabled")

        # concept type
        self.components.label(frame, 2, 0, "Concept Type",
                         tooltip="STANDARD: Standard finetuning with the sample as training target\n"
                                 "VALIDATION: Use concept for validation instead of training\n"
                                 "PRIOR_PREDICTION: Use the sample to make a prediction using the model as it was before training. This prediction is then used as the training target "
                                 "for the model in training. This can be used as regularisation and to preserve prior model knowledge while finetuning the model on other concepts. "
                                 "Only implemented for LoRA.",
                         wide_tooltip=True)
        self.components.options(frame, 2, 1, [str(x) for x in list(ConceptType)], ui_state, "type")

        # path
        self.components.label(frame, 3, 0, "Path",
                         tooltip="Path where the training data is located")
        self.components.path_entry(frame, 3, 1, ui_state, "path", mode="dir")
        self.components.button(frame, 3, 2, text="download now", command=controller.download_dataset_threaded,
                          tooltip="Download dataset from Huggingface now, for the purpose of previewing and statistics. Otherwise, it will be downloaded when you start training. Path must be a Huggingface repository.")

        # prompt source
        self.components.label(frame, 4, 0, "Prompt Source",
                         tooltip="The source for prompts used during training. When selecting \"From single text file\", select a text file that contains a list of prompts")
        prompt_path_entry = self.components.path_entry(frame, 4, 2, text_ui_state, "prompt_path", mode="file")

        def set_prompt_path_entry_enabled(option: str):
            self.components.set_widget_enabled(prompt_path_entry, option == 'concept')

        self.components.options_kv(frame, 4, 1, [
            ("From text file per sample", 'sample'),
            ("From single text file", 'concept'),
            ("From image file name", 'filename'),
        ], text_ui_state, "prompt_source", command=set_prompt_path_entry_enabled)
        set_prompt_path_entry_enabled(controller.concept.text.prompt_source)

        # include subdirectories
        self.components.label(frame, 5, 0, "Include Subdirectories",
                         tooltip="Includes images from subdirectories into the dataset")
        self._include_subdirs_switch = self.components.switch(frame, 5, 1, ui_state, "include_subdirectories")

        # image variations
        self.components.label(frame, 6, 0, "Image Variations",
                         tooltip="The number of different image versions to cache if latent caching is enabled.")
        self.components.entry(frame, 6, 1, ui_state, "image_variations")

        # text variations
        self.components.label(frame, 7, 0, "Text Variations",
                         tooltip="The number of different text versions to cache if latent caching is enabled.")
        self.components.entry(frame, 7, 1, ui_state, "text_variations")

        # balancing
        self.components.label(frame, 8, 0, "Balancing",
                         tooltip="The number of samples used during training. Use repeats to multiply the concept, or samples to specify an exact number of samples used in each epoch.")
        self.components.entry(frame, 8, 1, ui_state, "balancing")
        self.components.options(frame, 8, 2, [str(x) for x in list(BalancingStrategy)], ui_state, "balancing_strategy")

        # loss weight
        self.components.label(frame, 9, 0, "Loss Weight",
                         tooltip="The loss multiplyer for this concept.")
        self.components.entry(frame, 9, 1, ui_state, "loss_weight")

    def build_image_augmentation_tab(self, frame, controller, image_ui_state):
        # header
        self.components.label(frame, 0, 1, "Random",
                         tooltip="Enable this augmentation with random values")
        self.components.label(frame, 0, 2, "Fixed",
                         tooltip="Enable this augmentation with fixed values")
        self.components.label(
            frame, 0, 3, "Max Value",
            tooltip="Maximum amount of the augmentation",
        )

        # crop jitter
        self.components.label(frame, 1, 0, "Crop Jitter",
                         tooltip="Enables random cropping of samples")
        self.components.switch(frame, 1, 1, image_ui_state, "enable_crop_jitter")

        # random flip
        self.components.label(frame, 2, 0, "Random Flip",
                         tooltip="Randomly flip the sample during training")
        self.components.switch(frame, 2, 1, image_ui_state, "enable_random_flip")
        self.components.switch(frame, 2, 2, image_ui_state, "enable_fixed_flip")

        # random rotation
        self.components.label(frame, 3, 0, "Random Rotation",
                         tooltip="Randomly rotates the sample during training")
        self.components.switch(frame, 3, 1, image_ui_state, "enable_random_rotate")
        self.components.switch(frame, 3, 2, image_ui_state, "enable_fixed_rotate")
        self.components.entry(frame, 3, 3, image_ui_state, "random_rotate_max_angle", max_width=7)

        # random brightness
        self.components.label(frame, 4, 0, "Random Brightness",
                         tooltip="Randomly adjusts the brightness of the sample during training")
        self.components.switch(frame, 4, 1, image_ui_state, "enable_random_brightness")
        self.components.switch(frame, 4, 2, image_ui_state, "enable_fixed_brightness")
        self.components.entry(frame, 4, 3, image_ui_state, "random_brightness_max_strength", max_width=7)

        # random contrast
        self.components.label(frame, 5, 0, "Random Contrast",
                         tooltip="Randomly adjusts the contrast of the sample during training")
        self.components.switch(frame, 5, 1, image_ui_state, "enable_random_contrast")
        self.components.switch(frame, 5, 2, image_ui_state, "enable_fixed_contrast")
        self.components.entry(frame, 5, 3, image_ui_state, "random_contrast_max_strength", max_width=7)

        # random saturation
        self.components.label(frame, 6, 0, "Random Saturation",
                         tooltip="Randomly adjusts the saturation of the sample during training")
        self.components.switch(frame, 6, 1, image_ui_state, "enable_random_saturation")
        self.components.switch(frame, 6, 2, image_ui_state, "enable_fixed_saturation")
        self.components.entry(frame, 6, 3, image_ui_state, "random_saturation_max_strength", max_width=7)

        # random hue
        self.components.label(frame, 7, 0, "Random Hue",
                         tooltip="Randomly adjusts the hue of the sample during training")
        self.components.switch(frame, 7, 1, image_ui_state, "enable_random_hue")
        self.components.switch(frame, 7, 2, image_ui_state, "enable_fixed_hue")
        self.components.entry(frame, 7, 3, image_ui_state, "random_hue_max_strength", max_width=7)

        # random circular mask shrink
        self.components.label(frame, 8, 0, "Circular Mask Generation",
                         tooltip="Automatically create circular masks for masked training")
        self.components.switch(frame, 8, 1, image_ui_state, "enable_random_circular_mask_shrink")

        # random rotate and crop
        self.components.label(frame, 9, 0, "Random Rotate and Crop",
                         tooltip="Randomly rotate the training samples and crop to the masked region")
        self.components.switch(frame, 9, 1, image_ui_state, "enable_random_mask_rotate_crop")

        # circular mask generation
        self.components.label(frame, 10, 0, "Resolution Override",
                         tooltip="Override the resolution for this concept. Optionally specify multiple resolutions separated by a comma, or a single exact resolution in the format <width>x<height>")
        self.components.switch(frame, 10, 2, image_ui_state, "enable_resolution_override")
        self.components.entry(frame, 10, 3, image_ui_state, "resolution_override", max_width=22)

    def build_text_augmentation_tab(self, frame, controller, text_ui_state):
        shared_frame = self.components.section_frame(frame, 0, 0, framed=False)

        # tag shuffling
        self.components.label(shared_frame, 0, 0, "Tag Shuffling",
                         tooltip="Enables tag shuffling")
        shuffle_switch = self.components.switch(shared_frame, 0, 1, text_ui_state, "enable_tag_shuffling")

        # tag delimiter / keep tag count
        delimiter_widgets = (
            self.components.label(shared_frame, 1, 0, "Tag Delimiter",
                             tooltip="The delimiter between tags"),
            self.components.entry(shared_frame, 1, 1, text_ui_state, "tag_delimiter"),
        )
        keep_tags_widgets = (
            self.components.label(shared_frame, 2, 0, "Keep Tag Count",
                             tooltip="The number of tags at the start of the caption that are not shuffled or dropped"),
            self.components.entry(shared_frame, 2, 1, text_ui_state, "keep_tags_count"),
        )

        # grouped items frames
        dropout_frame = self.components.section_frame(frame, 1, 0)
        caps_frame = self.components.section_frame(frame, 2, 0)

        # tag dropout
        self.components.label(dropout_frame, 0, 0, "Tag Dropout",
                         tooltip="Enables random dropout for tags in the captions.")
        dropout_switch = self.components.switch(dropout_frame, 0, 1, text_ui_state, "tag_dropout_enable")
        dropout_widgets = (
            self.components.label(dropout_frame, 1, 0, "Dropout Mode",
                             tooltip="Method used to drop captions. 'Full' will drop the entire caption past the 'kept' tags with a certain probability, 'Random' will drop individual tags with the set probability, and 'Random Weighted' will linearly increase the probability of dropping tags, more likely to preseve tags near the front with full probability to drop at the end."),
            self.components.options_kv(dropout_frame, 1, 1, [
                ("Full", 'FULL'),
                ("Random", 'RANDOM'),
                ("Random Weighted", 'RANDOM WEIGHTED'),
            ], text_ui_state, "tag_dropout_mode", None),
            self.components.label(dropout_frame, 1, 2, "Probability",
                             tooltip="Probability to drop tags, from 0 to 1."),
            self.components.entry(dropout_frame, 1, 3, text_ui_state, "tag_dropout_probability"),
            self.components.label(dropout_frame, 2, 0, "Special Dropout Tags",
                             tooltip="List of tags which will be whitelisted/blacklisted by dropout. 'Whitelist' tags will never be dropped but all others may be, 'Blacklist' tags may be dropped but all others will never be, 'None' may drop any tags. Can specify either a delimiter-separated list in the field, or a file path to a .txt or .csv file with entries separated by newlines."),
            special_tags_mode_combo := self.components.options_kv(dropout_frame, 2, 1, [
                ("None", 'NONE'),
                ("Blacklist", 'BLACKLIST'),
                ("Whitelist", 'WHITELIST'),
            ], text_ui_state, "tag_dropout_special_tags_mode", None),
        )
        special_tags_widgets = (
            self.components.entry(dropout_frame, 2, 2, text_ui_state, "tag_dropout_special_tags"),
            self.components.label(dropout_frame, 3, 0, "Special Tags Regex",
                             tooltip="Interpret special tags with regex, such as 'photo.*' to match 'photo, photograph, photon' but not 'telephoto'. Includes exception for '/(' and '/)' syntax found in many booru/e6 tags."),
            self.components.switch(dropout_frame, 3, 1, text_ui_state, "tag_dropout_special_tags_regex"),
        )

        # capitalization randomization
        self.components.label(caps_frame, 0, 0, "Randomize Capitalization",
                         tooltip="Enables randomization of capitalization for tags in the caption.")
        caps_switch = self.components.switch(caps_frame, 0, 1, text_ui_state, "caps_randomize_enable")
        self.components.label(caps_frame, 0, 2, "Force Lowercase",
                         tooltip="If enabled, converts the caption to lowercase before any further processing.")
        self.components.switch(caps_frame, 0, 3, text_ui_state, "caps_randomize_lowercase")
        caps_widgets = (
            self.components.label(caps_frame, 1, 0, "Captialization Mode",
                             tooltip="Comma-separated list of types of capitalization randomization to perform. 'capslock' for ALL CAPS, 'title' for First Letter Of Every Word, 'first' for First word only, 'random' for rAndOMiZeD lEtTERs."),
            self.components.entry(caps_frame, 1, 1, text_ui_state, "caps_randomize_mode"),
            self.components.label(caps_frame, 1, 2, "Probability",
                             tooltip="Probability to randomize capitialization of each tag, from 0 to 1."),
            self.components.entry(caps_frame, 1, 3, text_ui_state, "caps_randomize_probability"),
        )

        self.components.align_grid_columns((shared_frame, dropout_frame, caps_frame), stretches=(0, 1, 1, 1))

        def update_enabled_states(*_):
            shuffle = shuffle_switch.isChecked()
            dropout = dropout_switch.isChecked()
            special = dropout and str(text_ui_state.get_var("tag_dropout_special_tags_mode").get()) != "NONE"
            caps = caps_switch.isChecked()

            for widgets, enabled in (
                (delimiter_widgets, shuffle or dropout or caps),
                (keep_tags_widgets, shuffle or dropout),
                (dropout_widgets, dropout),
                (special_tags_widgets, special),
                (caps_widgets, caps),
            ):
                for widget in widgets:
                    widget.setEnabled(enabled)

        for sig in (
            shuffle_switch.toggled,
            dropout_switch.toggled,
            special_tags_mode_combo.currentTextChanged,
            caps_switch.toggled,
        ):
            sig.connect(update_enabled_states)
        update_enabled_states()

    def _stat_num(self, value) -> str:
        pt = max(10.0, self.file_size_preview.font().pointSizeF()) + 1.0
        return f'<span style="font-size:{pt:g}pt; font-weight:600;">{value}</span>'

    def _plural(self, count, singular: str, plural: str) -> str:
        return f"{self._stat_num(count)} {singular if count == 1 else plural}"

    def _stat_pair(self, parent, row: int, col: int, title: str, tooltip: str) -> QLabel:
        self.components.label(parent, row, col, title, tooltip=tooltip)
        value = self.components.label(parent, row, col + 1, "-")
        self.components._layout(parent).setAlignment(value, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
        return value

    @staticmethod
    def _table_cell(table_lo: QGridLayout, row: int, col: int, *, header: bool = False) -> tuple[QFrame, QVBoxLayout]:
        cell = QFrame(table_lo.parentWidget())
        cell.setProperty("statCell", True)
        if row > 0:
            cell.setProperty("rowBorder", True)
        if col > 0:
            cell.setProperty("colBorder", True)
        lo = QVBoxLayout(cell)
        vpad = 4 if header else 5
        lo.setContentsMargins(10, vpad, 10, vpad)
        lo.setSpacing(1)
        table_lo.addWidget(cell, row, col)
        return cell, lo

    @staticmethod
    def _set_warning_count(widget: QLabel, value) -> None:
        widget.setText(str(value))
        active = isinstance(value, int) and value > 0
        if bool(widget.property("statWarning")) != active:
            widget.setProperty("statWarning", active)
            widget.style().unpolish(widget)
            widget.style().polish(widget)

    def _set_dist_row(self, key: str, values=None) -> None:
        row_cells = self._dist_rows.get(key)
        if row_cells is None:
            return
        if values is None:
            values = (("-", ""), ("-", ""), ("-", ""))
        for (val_lbl, sub_lbl), (text, subtext) in zip(row_cells, values, strict=True):
            val_lbl.setText(str(text))
            if sub_lbl is not None:
                sub_lbl.setText(subtext)
                sub_lbl.setToolTip(subtext)
                sub_lbl.setVisible(bool(subtext))

    def _style_bucket_ax(self) -> None:
        self.bucket_fig.set_facecolor(self.surface_color)
        self.bucket_ax.set_facecolor(self.surface_color)
        self.bucket_ax.spines['bottom'].set_color(self.text_color)
        self.bucket_ax.spines['left'].set_color(self.text_color)
        self.bucket_ax.tick_params(axis='x', colors=self.text_color, which="both")
        self.bucket_ax.tick_params(axis='y', colors=self.text_color, which="both")
        self.bucket_ax.xaxis.label.set_color(self.text_color)
        self.bucket_ax.yaxis.label.set_color(self.text_color)
        self.bucket_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        self.bucket_ax.spines['top'].set_visible(False)
        self.bucket_ax.spines['right'].set_visible(False)

    def build_concept_stats_tab(self, frame, controller):
        self.concept_stats_tab = frame
        show_video = controller.is_video_model()

        # toolbar
        toolbar = self.components.inline_frame(frame, 0, 0)
        tb_lo = self.components._layout(toolbar)
        tb_lo.setHorizontalSpacing(8)
        tb_lo.setColumnStretch(3, 1)
        self.refresh_basic_stats_button = self.components.button(
            master=toolbar, row=0, column=0, text="Refresh Basic", sticky="vw",
            command=lambda: controller.get_concept_stats_threaded(self, False, 9999),
            tooltip="Reload basic statistics for the concept directory",
        )
        self.refresh_advanced_stats_button = self.components.button(
            master=toolbar, row=0, column=1, text="Refresh Advanced", sticky="vw",
            command=lambda: controller.get_concept_stats_threaded(self, True, 9999),
            tooltip="Reload advanced statistics for the concept directory",
        )
        self.cancel_stats_button = self.components.button(
            master=toolbar, row=0, column=2, text="Abort Scan", sticky="vw",
            command=lambda: self._cancel_concept_stats(controller),
            tooltip="Stop the currently running scan if it's taking a long time - advanced scan will be slow on large folders and on HDDs",
        )
        self.processing_time = self.components.label(
            toolbar, 0, 4, "Scan: -", tooltip="Time taken to process concept directory",
        )
        self.processing_time.setProperty("statMuted", True)
        tb_lo.setAlignment(self.processing_time, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)

        # dataset & pairing summary cards
        top_row = self.components.inline_frame(frame, 1, 0)
        top_lo = self.components._layout(top_row)
        top_lo.setColumnStretch(0, 1)
        top_lo.setColumnStretch(1, 1)

        dataset_card = self.components.section_frame(top_row, 0, 0)
        d_lo = self.components._layout(dataset_card)
        d_lo.setVerticalSpacing(6)
        d_lo.setHorizontalSpacing(16)
        d_lo.setRowStretch(4, 1)
        d_lo.setColumnStretch(0, 1)
        d_lo.setColumnStretch(1, 1)
        self.components.header_label(dataset_card, 0, 0, "Dataset", colspan=2)

        dataset_items = [
            ("file_size_preview", "- MB", "Total size of all image, mask, and caption files in MB"),
            ("image_count_preview", "- Images", "Total number of image files, any of the extensions " + str(path_util.SUPPORTED_IMAGE_EXTENSIONS) + ", excluding '-masklabel.png and -condlabel.png'"),
            ("mask_count_preview", "- Masks", "Total number of mask files, any file ending in '-masklabel.png'"),
        ]
        if show_video:
            dataset_items.append((
                "video_count_preview", "- Videos",
                "Total number of video files, any of the extensions " + str(path_util.SUPPORTED_VIDEO_EXTENSIONS),
            ))
        else:
            self.video_count_preview = None
        dataset_items.extend([
            ("caption_count_preview", "- Captions", "Total number of caption files, any .txt file. With advanced scan, includes the total number of captions on separate lines across all files in parentheses."),
            ("dir_count_preview", "- Directories", "Total number of directories including and under (if 'include subdirectories' is enabled) the main concept directory"),
        ])
        for idx, (attr, text, tooltip) in enumerate(dataset_items):
            row, col = divmod(idx, 2)
            setattr(self, attr, self.components.label(dataset_card, row + 1, col, text, tooltip=tooltip))

        self.dir_count_preview.setVisible(bool(controller.concept.include_subdirectories))
        if hasattr(self, "_include_subdirs_switch"):
            self._include_subdirs_switch.toggled.connect(self.dir_count_preview.setVisible)

        pairing_card = self.components.section_frame(top_row, 0, 1)
        p_lo = self.components._layout(pairing_card)
        p_lo.setVerticalSpacing(6)
        p_lo.setHorizontalSpacing(12)
        p_lo.setRowStretch(4, 1)
        for col, stretch in enumerate((0, 1, 0, 1)):
            p_lo.setColumnStretch(col, stretch)
        self.components.header_label(pairing_card, 0, 0, "Pairing", colspan=4)

        pairing_items = [
            ("image_count_mask_preview", "Images w/ Masks", "Total number of image files with an associated mask"),
            ("mask_count_preview_unpaired", "Unpaired Masks", "Total number of mask files which lack a corresponding image file - if >0, check your data set!"),
            ("image_count_caption_preview", "Images w/ Captions", "Total number of image files with an associated caption"),
            ("caption_count_preview_unpaired", "Unpaired Captions", "Total number of caption files which lack a corresponding image file - if >0, check your data set! If using 'from file name' or 'from single text file' then this can be ignored."),
        ]
        if show_video:
            pairing_items.append((
                "video_count_caption_preview", "Videos w/ Captions",
                "Total number of video files with an associated caption",
            ))
        else:
            self.video_count_caption_preview = None
        for idx, (attr, title, tooltip) in enumerate(pairing_items):
            row, half = divmod(idx, 2)
            setattr(self, attr, self._stat_pair(pairing_card, row + 1, half * 2, title, tooltip))

        # distributions card
        dist_card = self.components.section_frame(frame, 2, 0)
        dist_lo = self.components._layout(dist_card)
        dist_lo.setVerticalSpacing(6)
        dist_lo.setColumnStretch(0, 1)
        self.components.header_label(dist_card, 0, 0, "Distributions")

        dist_table = QFrame(dist_card)
        dist_table.setProperty("statTable", True)
        dist_lo.addWidget(dist_table, 1, 0)
        table_lo = QGridLayout(dist_table)
        table_lo.setContentsMargins(0, 0, 0, 0)
        table_lo.setSpacing(0)
        table_lo.setColumnStretch(0, 0)
        for col in (1, 2, 3):
            table_lo.setColumnStretch(col, 1)

        self._table_cell(table_lo, 0, 0, header=True)
        for col, text in enumerate(("Min", "Avg", "Max"), start=1):
            cell, cell_lo = self._table_cell(table_lo, 0, col, header=True)
            hdr = QLabel(text, cell)
            hdr.setProperty("statMuted", True)
            cell_lo.addWidget(hdr)

        dist_specs = [
            ("pixels", "Resolution", "Image resolution statistics by pixel count (width * height)"),
            ("caption", "Caption Length", "Caption character and word counts. For token count, assume ~2 tokens/word"),
        ]
        if show_video:
            dist_specs.extend([
                ("length", "Video Length", "Video duration in number of frames"),
                ("fps", "Video FPS", "Video frame rate (frames per second)"),
            ])

        self._dist_rows = {}
        for row_idx, (key, title, tooltip) in enumerate(dist_specs, start=1):
            cell, cell_lo = self._table_cell(table_lo, row_idx, 0)
            metric_lbl = QLabel(title, cell)
            metric_lbl.setProperty("formLabel", "field")
            metric_lbl.setToolTip(format_tooltip(tooltip))
            cell_lo.addWidget(metric_lbl)
            cell_lo.addStretch(1)

            cells = []
            for col, with_sub in ((1, True), (2, False), (3, True)):
                dcell, dlo = self._table_cell(table_lo, row_idx, col)
                val_lbl = QLabel("-", dcell)
                dlo.addWidget(val_lbl)
                sub_lbl = _SimplifiedLabel(dcell) if with_sub else None
                if sub_lbl is not None:
                    dlo.addWidget(sub_lbl)
                dlo.addStretch(1)
                cells.append((val_lbl, sub_lbl))
            self._dist_rows[key] = tuple(cells)

        # aspect bucketing card
        bucket_section = self.components.section_frame(frame, 3, 0)
        b_lo = self.components._layout(bucket_section)
        b_lo.setVerticalSpacing(6)
        b_lo.setColumnStretch(0, 0)
        b_lo.setColumnStretch(1, 1)
        self.components.header_label(
            bucket_section, 0, 0, "Aspect Bucketing", colspan=2,
            tooltip="Graph of all possible buckets and the number of images in each one, defined as height/width. Buckets range from 0.25 (4:1 extremely wide) to 4 (1:4 extremely tall). "
                    "Images which don't match a bucket exactly are cropped to the nearest one.",
        )
        small_lbl = self.components.label(
            bucket_section, 1, 0, "Smallest Buckets:",
            tooltip="Image buckets with the least nonzero total images - if 'batch size' is larger than this, these images will be ignored during training! See the wiki for more details.",
        )
        small_lbl.setProperty("statMuted", True)
        b_lo.setAlignment(small_lbl, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.small_bucket_preview = self.components.label(bucket_section, 1, 1, "-")
        self.small_bucket_preview.setWordWrap(True)
        self.small_bucket_preview.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.small_bucket_preview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        b_lo.setAlignment(self.small_bucket_preview, Qt.AlignmentFlag(0))

        plt.set_loglevel('WARNING')
        self.bucket_fig, self.bucket_ax = plt.subplots(figsize=(7, 2.3))
        self.canvas = NonZoomingFigureCanvas(self.bucket_fig)
        self.canvas.setMinimumHeight(200)
        self.bucket_fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.24)
        tokens = theme.active_tokens()
        self.text_color = tokens["text"]
        self.surface_color = tokens["surface"]
        self._style_bucket_ax()
        b_lo.addWidget(self.canvas, 2, 0, 1, 2)

    def _update_concept_stats(self, controller):
        stats = controller.concept.concept_stats

        # file size & scan duration
        self.file_size_preview.setText(f"{self._stat_num(int(stats['file_size'] / 1048576))} MB")
        self.processing_time.setText(f"Scan: {round(stats['processing_time'], 2)} s")

        # directory, image, video, mask, caption counts
        self.dir_count_preview.setText(self._plural(stats["directory_count"], "Directory", "Directories"))
        self.dir_count_preview.setVisible(bool(controller.concept.include_subdirectories))
        self.image_count_preview.setText(self._plural(stats["image_count"], "Image", "Images"))
        self.image_count_mask_preview.setText(str(stats["image_with_mask_count"]))
        self.image_count_caption_preview.setText(str(stats["image_with_caption_count"]))

        if self.video_count_preview is not None:
            self.video_count_preview.setText(self._plural(stats["video_count"], "Video", "Videos"))
        if self.video_count_caption_preview is not None:
            self.video_count_caption_preview.setText(str(stats["video_with_caption_count"]))

        self.mask_count_preview.setText(self._plural(stats["mask_count"], "Mask", "Masks"))
        self._set_warning_count(self.mask_count_preview_unpaired, stats["unpaired_masks"])

        caption_count = stats["caption_count"]
        subcaption_count = stats["subcaption_count"]
        if subcaption_count > caption_count:
            caption_text = f"{self._stat_num(caption_count)} ({self._stat_num(subcaption_count)} multi-line) Captions"
        else:
            caption_text = self._plural(caption_count, "Caption", "Captions")
        self.caption_count_preview.setText(caption_text)
        self._set_warning_count(self.caption_count_preview_unpaired, stats["unpaired_captions"])

        # resolution info
        max_pixels = stats["max_pixels"]
        avg_pixels = stats["avg_pixels"]
        min_pixels = stats["min_pixels"]
        if any(isinstance(x, str) for x in (max_pixels, avg_pixels, min_pixels)) or stats["image_count"] == 0:
            self._set_dist_row("pixels")
        else:
            avg_side = int(math.sqrt(avg_pixels))
            self._set_dist_row("pixels", (
                (f"{round(min_pixels[0] / 1000000, 2)} MP, {min_pixels[2]}", str(min_pixels[1])),
                (f"{round(avg_pixels / 1000000, 2)} MP, ~{avg_side}w x {avg_side}h", ""),
                (f"{round(max_pixels[0] / 1000000, 2)} MP, {max_pixels[2]}", str(max_pixels[1])),
            ))

        # video length and fps info
        if "length" in self._dist_rows:
            max_length = stats["max_length"]
            avg_length = stats["avg_length"]
            min_length = stats["min_length"]
            max_fps = stats["max_fps"]
            avg_fps = stats["avg_fps"]
            min_fps = stats["min_fps"]
            if any(isinstance(x, str) for x in (max_length, avg_length, min_length)) or stats["video_count"] == 0:
                self._set_dist_row("length")
                self._set_dist_row("fps")
            else:
                self._set_dist_row("length", (
                    (f"{int(min_length[0])} frames", str(min_length[1])),
                    (f"{int(avg_length)} frames", ""),
                    (f"{int(max_length[0])} frames", str(max_length[1])),
                ))
                self._set_dist_row("fps", (
                    (f"{int(min_fps[0])} fps", str(min_fps[1])),
                    (f"{int(avg_fps)} fps", ""),
                    (f"{int(max_fps[0])} fps", str(max_fps[1])),
                ))

        # caption info
        max_caption_length = stats["max_caption_length"]
        avg_caption_length = stats["avg_caption_length"]
        min_caption_length = stats["min_caption_length"]
        if any(isinstance(x, str) for x in (max_caption_length, avg_caption_length, min_caption_length)) or stats["caption_count"] == 0:
            self._set_dist_row("caption")
        else:
            self._set_dist_row("caption", (
                (f"{min_caption_length[0]} chars, {min_caption_length[2]} words", str(min_caption_length[1])),
                (f"{int(avg_caption_length[0])} chars, {int(avg_caption_length[1])} words", ""),
                (f"{max_caption_length[0]} chars, {max_caption_length[2]} words", str(max_caption_length[1])),
            ))

        # aspect bucketing
        aspect_buckets = stats["aspect_buckets"]
        nonzero = sorted({v for v in aspect_buckets.values() if v > 0})
        if nonzero:
            smallest = set(nonzero[:2])
            self.small_bucket_preview.setText(", ".join(
                f"{self.decimal_to_aspect_ratio(k)} ({v})"
                for k, v in aspect_buckets.items() if v in smallest
            ))
        else:
            self.small_bucket_preview.setText("-")

        self.bucket_ax.cla()
        self._style_bucket_ax()
        if aspect_buckets:
            aspect_ratios = [self.decimal_to_aspect_ratio(x) for x in aspect_buckets]
            counts = list(aspect_buckets.values())
            b = self.bucket_ax.bar(aspect_ratios, counts)
            self.bucket_ax.bar_label(b, color=self.text_color)
            max_count = max(counts)
            if max_count > 0:
                self.bucket_ax.set_ylim(0, max_count * 1.18)
            n = len(aspect_buckets)
            sec = self.bucket_ax.secondary_xaxis(location=-0.18)
            sec.spines["bottom"].set_linewidth(0)
            sec.set_xticks([0, (n - 1) / 2, n - 1], labels=["Wide", "Square", "Tall"])
            sec.tick_params('x', length=0, colors=self.text_color)
        self.canvas.draw()

    def decimal_to_aspect_ratio(self, value : float):
        #find closest fraction to decimal aspect value and convert to a:b format
        aspect_fraction = fractions.Fraction(value).limit_denominator(16)
        aspect_string = f'{aspect_fraction.denominator}:{aspect_fraction.numerator}'
        return aspect_string

    def _disable_scan_buttons(self):
        self.refresh_basic_stats_button.setEnabled(False)
        self.refresh_advanced_stats_button.setEnabled(False)

    def _enable_scan_buttons(self):
        self.refresh_basic_stats_button.setEnabled(True)
        self.refresh_advanced_stats_button.setEnabled(True)

    def _cancel_concept_stats(self, controller):
        controller.cancel_scan_flag.set()


class ConceptWindowView(BaseConceptWindowView, QDialog):
    def __init__(
            self,
            parent,
            controller: ConceptWindowController,
            ui_state,
            image_ui_state,
            text_ui_state,
    ):
        QDialog.__init__(self, parent)
        BaseConceptWindowView.__init__(self, pyside6_components)

        self.controller = controller
        self.image_preview_file_index = 0
        self._preview_augmentations = True

        self.setWindowTitle("Concept")
        self.resize(800, 720)

        outer = QGridLayout(self)
        outer.setRowStretch(0, 1)

        tabs = QTabWidget(self)
        outer.addWidget(tabs, 0, 0)

        _pad = pyside6_components.PAD

        # --- general tab ---
        gen_scroll = QScrollArea()
        gen_scroll.setWidgetResizable(True)
        gen_frame = QWidget()
        gen_scroll.setWidget(gen_frame)
        pyside6_components._layout(gen_frame).setContentsMargins(_pad, _pad, _pad, _pad)
        pyside6_components._layout(gen_frame).setColumnStretch(1, 1)
        pyside6_components._layout(gen_frame).setColumnStretch(2, 1)
        self.build_general_tab(gen_frame, controller, ui_state, text_ui_state)
        pyside6_components._pack_form(gen_frame)
        tabs.addTab(gen_scroll, "general")

        # --- image augmentation tab ---
        img_scroll = QScrollArea()
        img_scroll.setWidgetResizable(True)
        img_outer = QWidget()
        img_scroll.setWidget(img_outer)
        lo_img_outer = pyside6_components._layout(img_outer)
        lo_img_outer.setContentsMargins(_pad, _pad, _pad, _pad)
        lo_img_outer.setColumnStretch(0, 1)

        # form in its own widget so the preview panel can't affect row heights
        img_form = QWidget(img_outer)
        img_form_lo = pyside6_components._layout(img_form)
        img_form_lo.setColumnStretch(3, 1)
        self.build_image_augmentation_tab(img_form, controller, image_ui_state)
        pyside6_components._pack_form(img_form)
        lo_img_outer.addWidget(img_form, 0, 0, Qt.AlignTop)

        # preview panel alongside the form
        image_preview, filename_preview, caption_preview = controller.get_preview_image(
            self.image_preview_file_index, self._preview_augmentations
        )
        preview_panel = QWidget(img_outer)
        pb_lo = QGridLayout(preview_panel)

        self._image_label = QLabel(preview_panel)
        self._image_label.setFixedSize(300, 300)
        self._image_label.setPixmap(QPixmap.fromImage(ImageQt(image_preview.convert("RGBA"))).scaled(300, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        pb_lo.addWidget(self._image_label, 0, 0, 1, 3)

        prev_btn = QPushButton("<", preview_panel)
        prev_btn.setFixedWidth(40)
        prev_btn.clicked.connect(self._prev_image_preview)
        update_btn = QPushButton("Update Preview", preview_panel)
        update_btn.clicked.connect(self._update_image_preview)
        next_btn = QPushButton(">", preview_panel)
        next_btn.setFixedWidth(40)
        next_btn.clicked.connect(self._next_image_preview)
        self._aug_checkbox = QCheckBox("Show Augmentations", preview_panel)
        self._aug_checkbox.setChecked(True)
        self._aug_checkbox.toggled.connect(lambda checked: self._on_aug_toggle(checked))
        pb_lo.addWidget(prev_btn, 1, 0)
        pb_lo.addWidget(update_btn, 1, 1)
        pb_lo.addWidget(next_btn, 1, 2)
        pb_lo.addWidget(self._aug_checkbox, 2, 0, 1, 3)

        self._filename_label = QLabel(filename_preview, preview_panel)
        self._filename_label.setWordWrap(True)
        self._filename_label.setFixedWidth(300)
        pb_lo.addWidget(self._filename_label, 3, 0, 1, 3)

        self._caption_box = QTextEdit(preview_panel)
        self._caption_box.setReadOnly(True)
        self._caption_box.setPlainText(caption_preview)
        self._caption_box.setFixedSize(300, 150)
        pb_lo.addWidget(self._caption_box, 4, 0, 1, 3)

        lo_img_outer.addWidget(preview_panel, 0, 1, Qt.AlignTop)
        tabs.addTab(img_scroll, "image augmentation")

        # --- text augmentation tab ---
        text_scroll = QScrollArea()
        text_scroll.setWidgetResizable(True)
        text_frame = QWidget()
        text_scroll.setWidget(text_frame)
        pyside6_components._layout(text_frame).setContentsMargins(_pad, _pad, _pad, _pad)
        pyside6_components._layout(text_frame).setColumnStretch(0, 1)
        self.build_text_augmentation_tab(text_frame, controller, text_ui_state)
        pyside6_components._pack_form(text_frame)
        tabs.addTab(text_scroll, "text augmentation")

        # --- statistics tab ---
        stats_scroll = QScrollArea()
        stats_scroll.setWidgetResizable(True)
        stats_frame = QWidget()
        stats_scroll.setWidget(stats_frame)
        stats_lo = pyside6_components._layout(stats_frame)
        stats_lo.setContentsMargins(_pad, _pad, _pad, _pad)
        stats_lo.setColumnStretch(0, 1)
        stats_lo.setVerticalSpacing(_pad)
        self.build_concept_stats_tab(stats_frame, controller)
        pyside6_components._pack_form(stats_frame)

        tabs.addTab(stats_scroll, "statistics")

        ok = QPushButton("ok", self)
        ok.clicked.connect(self._ok)
        outer.addWidget(ok, 1, 0)

        #automatic concept scan
        self.scan_thread = threading.Thread(target=controller.auto_update_concept_stats, args=[self], daemon=True)
        self.scan_thread.start()


    def _on_aug_toggle(self, checked: bool):
        self._preview_augmentations = checked
        self._update_image_preview()

    def _prev_image_preview(self):
        self.image_preview_file_index = max(self.image_preview_file_index - 1, 0)
        self._update_image_preview()

    def _next_image_preview(self):
        self.image_preview_file_index += 1
        self._update_image_preview()

    def _update_image_preview(self):
        image_preview, filename_preview, caption_preview = self.controller.get_preview_image(
            self.image_preview_file_index, self._preview_augmentations
        )
        self._image_label.setPixmap(
            QPixmap.fromImage(ImageQt(image_preview.convert("RGBA"))).scaled(300, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        self._filename_label.setText(filename_preview)
        self._caption_box.setPlainText(caption_preview)

    def _cleanup(self):
        # stop the background scan thread (reuses the Abort Scan mechanism) so it
        # stops touching this window's widgets, and release the matplotlib figure
        self.controller.cancel_scan_flag.set()
        if self.bucket_fig is not None:
            plt.close(self.bucket_fig)
            self.bucket_fig = None

    def closeEvent(self, event):
        # also reached when the window is closed via the OS X button
        self._cleanup()
        super().closeEvent(event)

    def _ok(self):
        self._cleanup()
        self.accept()
