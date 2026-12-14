"""
main.py
Точка входа в систему видеонаблюдения и распознавания лиц.

Запуск:
    python main.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.gui import App


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
