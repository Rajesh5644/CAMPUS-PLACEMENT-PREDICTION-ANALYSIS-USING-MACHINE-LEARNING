# Placement Prediction — Campus Placement Analysis

This Django project performs predictive modeling and analysis for campus placements using machine learning techniques. It includes a web UI for uploading/viewing data and running placement predictions.

## Project structure
- `manage.py` — Django management script
- `Placement_prediction/` — Django project settings and URLs
- `admins/`, `users/` — Django apps for admin and user functionality
- `media/Placement_Data_Full_Class.csv` — dataset used for modeling

## Requirements
- Python 3.8+ (use virtualenv)
- Install dependencies:

```
pip install -r requirements.txt
```

## Setup & Run
1. Apply migrations:

```
python manage.py migrate
```

2. Create a superuser (optional):

```
python manage.py createsuperuser
```

3. Run the development server:

```
python manage.py runserver
```

Open http://127.0.0.1:8000/ in your browser.

## Data
- Example dataset is available at `media/Placement_Data_Full_Class.csv`.

## Notes
- Templates are in the `templates/` folder; static assets are in `static/`.
- Tests and additional ML model code may be in app modules (`admins`, `users`).

If you want the README expanded (installation steps, model training details, or usage examples), tell me what you'd like added.
