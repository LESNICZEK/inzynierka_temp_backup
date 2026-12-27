import sys

from PyQt6.QtWidgets import QApplication

from ..paths import root_log
from .controller import GameController
from .main_window import MainWindow


def run_gui(nicknames, stacks, bot_kinds, predictor=None, seed=None,
            log_path=None, foundation=None, foundations=None, almm_predictor=None):
    application = QApplication.instance() or QApplication(sys.argv)
    controller = GameController(nicknames, stacks, bot_kinds,
                                log_path or root_log(), seed=seed,
                                foundation=foundation, predictor=predictor,
                                foundations=foundations, almm_predictor=almm_predictor)
    window = MainWindow(controller)
    window.show()
    controller.start()
    return application.exec()
