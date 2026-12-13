from abc import ABC, abstractmethod

from modules.ui.TimestepDistributionWindowController import TimestepDistributionWindowController
from modules.util.enum.TimestepDistribution import TimestepDistribution
from modules.util.ui import pyside6_components
from modules.util.ui.pyside6_util import QtABCMeta
from modules.util.ui.validation_helpers import check_range

from matplotlib import pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PySide6.QtWidgets import QDialog, QGridLayout, QPushButton, QWidget


class BaseTimestepDistributionWindowView(ABC):
    def __init__(self, components):
        self.components = components

    @abstractmethod
    def create_distribution_parameters(self, frame, row, ui_state): pass

    # static, because it is also used by the training tab
    @staticmethod
    def build_distribution_parameters(components, frame, row, ui_state, distribution: TimestepDistribution,
                                      max_width: int | None = None) -> list:
        positive = check_range(lower=0, lower_inclusive=False)

        match distribution:
            case TimestepDistribution.LOGIT_NORMAL:
                return [
                    # logit std
                    components.label(frame, row, 0, "Logit Std",
                                     tooltip="Standard deviation of the normal distribution before the sigmoid. Lower values concentrate the training on fewer timesteps."),
                    components.entry(frame, row, 1, ui_state, "timestep_logit_normal_std", max_width=max_width,
                                     required=True, extra_validate=positive),
                ]
            case TimestepDistribution.BETA:
                return [
                    # alpha
                    components.label(frame, row, 0, "Alpha",
                                     tooltip="Alpha parameter of the beta distribution. Values below 1 train more on timesteps close to 0. The paper 'Beta-Tuned Timestep Diffusion Model' recommends Alpha 0.8 and Beta 1 for diffusion models. Alpha 1 and Beta 1 is a uniform distribution."),
                    components.entry(frame, row, 1, ui_state, "timestep_beta_alpha", max_width=max_width,
                                     required=True, extra_validate=positive),

                    # beta
                    components.label(frame, row + 1, 0, "Beta",
                                     tooltip="Beta parameter of the beta distribution. Values below 1 train more on timesteps close to 1000. Alpha 1 and Beta 1 is a uniform distribution."),
                    components.entry(frame, row + 1, 1, ui_state, "timestep_beta_beta", max_width=max_width,
                                     required=True, extra_validate=positive),
                ]
            case TimestepDistribution.INVERTED_PARABOLA:
                return [
                    # curvature
                    components.label(frame, row, 0, "Curvature",
                                     tooltip="Curvature of the parabola. 0 is a uniform distribution, higher values train more on the middle timesteps. Chroma was trained with 7.7."),
                    components.entry(frame, row, 1, ui_state, "timestep_parabola_curvature", max_width=max_width,
                                     required=True, extra_validate=check_range(lower=0)),
                ]
            case _:
                return []

    def build_content(self, frame, controller, ui_state):
        # timestep distribution
        self.components.label(frame, 0, 0, "Timestep Distribution",
                         tooltip="Selects the function to sample timesteps during training",
                         wide_tooltip=True)
        self.components.options(frame, 0, 1, controller.get_distribution_options(), ui_state,
                           "timestep_distribution")

        # min noising strength
        self.components.label(frame, 1, 0, "Min Noising Strength",
                         tooltip="Specifies the minimum noising strength used during training. This can help to improve composition, but prevents finer details from being trained. Applied before timestep shifting, so the actual minimum timestep is higher if the shift is above 1.")
        self.components.entry(frame, 1, 1, ui_state, "min_noising_strength")

        # max noising strength
        self.components.label(frame, 2, 0, "Max Noising Strength",
                         tooltip="Specifies the maximum noising strength used during training. This can be useful to reduce overfitting, but also reduces the impact of training samples on the overall image composition. Applied before timestep shifting, so the actual maximum timestep is higher if the shift is above 1.")
        self.components.entry(frame, 2, 1, ui_state, "max_noising_strength")

        # parameters of the selected distribution
        self.create_distribution_parameters(frame, 3, ui_state)

        # timestep shift
        self.components.label(frame, 5, 0, "Timestep Shift",
                         tooltip="Shift the timestep distribution. Use the preview to see more details.")
        self.components.entry(frame, 5, 1, ui_state, "timestep_shift")

        # dynamic timestep shifting
        self.components.label(frame, 6, 0, "Dynamic Timestep Shifting",
                         tooltip="Dynamically shift the timestep distribution based on resolution. If enabled, the shifting parameters are taken from the model's scheduler configuration and Timestep Shift is ignored. Dynamic Timestep Shifting is not shown in the preview. For Ideogram, the shifting instead follows the model's own resolution-aware sampling schedule. Note: For Z-Image, the dynamic shifting parameters are likely wrong and unknown. Use with care or set your own, fixed shift.", wide_tooltip=True)
        self.components.switch(frame, 6, 1, ui_state, "dynamic_timestep_shifting")


class TimestepDistributionWindowView(BaseTimestepDistributionWindowView, QDialog, metaclass=QtABCMeta):
    def __init__(self, parent, controller: TimestepDistributionWindowController, ui_state):
        QDialog.__init__(self, parent)
        BaseTimestepDistributionWindowView.__init__(self, pyside6_components)

        # delete on close so entry widgets and the field validators they register globally are freed, not leaked
        self.finished.connect(self.deleteLater)

        self.setWindowTitle("Timestep Distribution")
        self.resize(900, 600)
        self._controller = controller

        outer = QGridLayout(self)
        outer.setRowStretch(0, 1)

        scroll, frame = pyside6_components.scrollable_frame(self)
        lo = pyside6_components._layout(frame)
        lo.setColumnStretch(1, 1)

        # separate frame, because empty rows would take up space if the preview spanned them
        form = QWidget(frame)
        lo.addWidget(form, 0, 0)
        self.build_content(form, controller, ui_state)
        pyside6_components._pack_form(form)

        fig, self._ax = plt.subplots()
        self._canvas = FigureCanvasQTAgg(fig)
        lo.addWidget(self._canvas, 0, 1)
        self._update_preview()

        update_btn = QPushButton("Update Preview", frame)
        update_btn.clicked.connect(self._update_preview)
        lo.addWidget(update_btn, 1, 1)

        outer.addWidget(scroll, 0, 0)

        ok = QPushButton("ok", self)
        ok.clicked.connect(self.accept)
        outer.addWidget(ok, 1, 0)

    # static, because it is also used by the training tab
    @staticmethod
    def create_distribution_parameters(frame, row, ui_state, max_width: int | None = None):
        widgets = []

        def refresh():
            for widget in widgets:
                # remove from the layout immediately, so that the empty rows don't take up space
                frame.layout().removeWidget(widget)
                widget.hide()
                widget.deleteLater()

            distribution = TimestepDistribution[str(ui_state.get_var("timestep_distribution").get())]
            widgets[:] = BaseTimestepDistributionWindowView.build_distribution_parameters(
                pyside6_components, frame, row, ui_state, distribution, max_width)

        trace_id = ui_state.add_var_trace("timestep_distribution", refresh)
        frame.destroyed.connect(lambda: ui_state.remove_var_trace("timestep_distribution", trace_id))
        refresh()

    def _update_preview(self):
        self._ax.cla()
        self._ax.hist(self._controller.generate_preview_data(), bins=1000, range=(0, 1000))
        self._canvas.draw()
