"""Находит корень проекта и делает его рабочей директорией.

Все скрипты пишут/читают data/, models/, logs/, mlflow.db относительно
корня проекта, поэтому при старте делаем chdir в корень — тогда неважно,
откуда запущен скрипт (локально, в Docker, в Airflow).
"""

import os


def init_project_dir():
    root = os.getenv('PROJECT_DIR')
    if not root:
        d = os.path.dirname(os.path.abspath(__file__))
        while d != os.path.dirname(d):
            if os.path.isdir(os.path.join(d, 'src')) and \
               os.path.exists(os.path.join(d, 'requirements.txt')):
                root = d
                break
            d = os.path.dirname(d)
    if not root:
        root = os.getcwd()
    os.chdir(root)
    return root
