from modules.ui.SampleFrameController import SampleFrameController
from modules.util.enum.NoiseScheduler import NoiseScheduler
from modules.util.ui import pyside6_components
from modules.util.ui.validation_helpers import validate_override_shift

from PySide6.QtWidgets import QWidget


class BaseSampleFrameView:
    def __init__(self, components):
        self.components = components

    def build_content(
            self,
            top_frame,
            bottom_frame,
            ui_state,
            controller,
            include_prompt,
            include_settings,
            prompt_lines: int = 5,
            max_prompt_lines: int = 20,
    ):
        is_flow_matching = controller.is_flow_matching()
        is_inpainting_model = controller.is_inpainting_model()
        is_video_model = controller.is_video_model()
        if include_prompt:
            has_clip_text_encoder = controller.has_clip_text_encoder()
            # prompt
            self.components.label(top_frame, 0, 0, "prompt:")
            if has_clip_text_encoder:
                self.components.entry(top_frame, 0, 1, ui_state, "prompt")
            else:
                self.components.text_box(
                    top_frame, 0, 1, ui_state, "prompt",
                    lines=prompt_lines, resizable=True, max_lines=max_prompt_lines,
                )

            # negative prompt
            if controller.supports_negative_prompt():
                self.components.label(top_frame, 1, 0, "negative prompt:")
                if has_clip_text_encoder:
                    self.components.entry(top_frame, 1, 1, ui_state, "negative_prompt", allow_empty=True)
                else:
                    self.components.text_box(
                        top_frame, 1, 1, ui_state, "negative_prompt",
                        lines=prompt_lines, resizable=True, max_lines=max_prompt_lines,
                    )

        if include_settings:
            # width
            self.components.label(bottom_frame, 0, 0, "width:")
            self.components.entry(bottom_frame, 0, 1, ui_state, "width")

            # height
            self.components.label(bottom_frame, 0, 2, "height:")
            self.components.entry(bottom_frame, 0, 3, ui_state, "height")

            if is_video_model:
                # frames
                self.components.label(bottom_frame, 1, 0, "frames:",
                                      tooltip="Number of frames to generate. Only used when generating videos.")
                self.components.entry(bottom_frame, 1, 1, ui_state, "frames")

                # length
                self.components.label(bottom_frame, 1, 2, "length:",
                                      tooltip="Length in seconds of audio output.")
                self.components.entry(bottom_frame, 1, 3, ui_state, "length")

            # seed
            self.components.label(bottom_frame, 2, 0, "seed:")
            seed_entry = self.components.entry(bottom_frame, 2, 1, ui_state, "seed")

            # random seed
            def update_seed_enabled():
                self.components.set_widget_enabled(seed_entry, not bool(ui_state.get_var("random_seed").get()))

            self.components.label(bottom_frame, 2, 2, "random seed:")
            self.components.switch(bottom_frame, 2, 3, ui_state, "random_seed", command=update_seed_enabled)
            update_seed_enabled()

            # cfg scale
            self.components.label(bottom_frame, 3, 0, "cfg scale:")
            self.components.entry(bottom_frame, 3, 1, ui_state, "cfg_scale")

            # sampler
            if not is_flow_matching:
                self.components.label(bottom_frame, 4, 2, "sampler:")
                self.components.options_kv(bottom_frame, 4, 3, [
                    ("DDIM", NoiseScheduler.DDIM),
                    ("Euler", NoiseScheduler.EULER),
                    ("Euler A", NoiseScheduler.EULER_A),
                    # ("DPM++", NoiseScheduler.DPMPP), # TODO: produces noisy samples
                    # ("DPM++ SDE", NoiseScheduler.DPMPP_SDE), # TODO: produces noisy samples
                    ("UniPC", NoiseScheduler.UNIPC),
                    ("Euler Karras", NoiseScheduler.EULER_KARRAS),
                    ("DPM++ Karras", NoiseScheduler.DPMPP_KARRAS),
                    ("DPM++ SDE Karras", NoiseScheduler.DPMPP_SDE_KARRAS),
                    ("UniPC Karras", NoiseScheduler.UNIPC_KARRAS)
                ], ui_state, "noise_scheduler")

            # steps
            self.components.label(bottom_frame, 4, 0, "steps:")
            self.components.entry(bottom_frame, 4, 1, ui_state, "diffusion_steps")

            if is_flow_matching:
                self.components.label(bottom_frame, 5, 0, "override shift:",
                                      tooltip="Leave blank to use the model's default the timestep schedule. Enter 1 for a neutral shift. "
                                              "Values below or above 1 shift in the opposite directions.")
                self.components.entry(bottom_frame, 5, 1, ui_state, "override_shift", extra_validate=validate_override_shift)

            # inpainting
            if is_inpainting_model:
                self.components.label(bottom_frame, 6, 0, "inpainting:",
                                      tooltip="Enables inpainting sampling. Only available when sampling from an inpainting model.")
                self.components.switch(bottom_frame, 6, 1, ui_state, "sample_inpainting")

                # base image path
                self.components.label(bottom_frame, 7, 0, "base image path:",
                                      tooltip="The base image used when inpainting.")
                self.components.path_entry(bottom_frame, 7, 1, ui_state, "base_image_path",
                                           mode="file",
                                           allow_model_files=False,
                                           allow_image_files=True,
                                           )

                # mask image path
                self.components.label(bottom_frame, 7, 2, "mask image path:",
                                      tooltip="The mask used when inpainting.")
                self.components.path_entry(bottom_frame, 7, 3, ui_state, "mask_image_path",
                                           mode="file",
                                           allow_model_files=False,
                                           allow_image_files=True,
                                           )


class SampleFrameView(BaseSampleFrameView, QWidget):
    def __init__(
            self,
            parent: QWidget,
            controller: SampleFrameController,
            ui_state,
            include_prompt: bool = True,
            include_settings: bool = True,
            prompt_lines: int = 5,
            max_prompt_lines: int = 20,
    ):
        QWidget.__init__(self, parent)
        BaseSampleFrameView.__init__(self, pyside6_components)

        outer = pyside6_components._layout(self)
        outer.setColumnStretch(0, 1)
        if include_prompt and include_settings:
            outer.setRowStretch(1, 1)

        top_frame = None
        if include_prompt:
            top_frame = QWidget(self)
            top_lo = pyside6_components._layout(top_frame)
            top_lo.setColumnStretch(1, 1)
            outer.addWidget(top_frame, 0, 0)

        bottom_frame = None
        if include_settings:
            bottom_frame = QWidget(self)
            bot_lo = pyside6_components._layout(bottom_frame)
            bot_lo.setColumnStretch(1, 1)
            bot_lo.setColumnStretch(3, 1)
            row = 1 if include_prompt else 0
            outer.addWidget(bottom_frame, row, 0)

        self.build_content(
            top_frame, bottom_frame, ui_state, controller, include_prompt, include_settings,
            prompt_lines=prompt_lines, max_prompt_lines=max_prompt_lines,
        )

        if top_frame is not None:
            pyside6_components._pack_form(top_frame)
        if bottom_frame is not None:
            pyside6_components._pack_form(bottom_frame)
