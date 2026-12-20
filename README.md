# Machine Learning for Structural Engineering: web applications

Two small Streamlit applications from the project *Machine Learning for Structural Engineering: A Hands-on Approach for Undergraduate Students* (UREP 32-0220-250160, Qatar University).

| Application | What it does | Models |
|---|---|---|
| Strength and failure mode | Predicts the compressive strength of concrete, the shear strength of beams without stirrups and the failure mode of columns | Gradient boosting, Gaussian process |
| Concrete inspection | Names the main damage, draws boxes around it and marks the damaged area | ResNet50, YOLO11s, DeepLabV3+ |

**For teaching only.** Do not use the results for design or for a safety decision.

## Run on your computer

Python 3.12 or newer is needed.

```
pip install -r requirements.txt
streamlit run app.py
```

## Run online

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io) with your GitHub account.
2. Choose **Create app**, then this repository and the file `app.py`.
3. In **Advanced settings**, choose Python 3.12 or newer, then choose **Deploy**.

## Files

- `app.py`: start page and menu
- `views/`: the pages of the applications
- `ui.py`: style, result cards and drawings of the beam and the column
- `predict.py`: runs the models for concrete, beams and columns
- `mechanics.py`: ACI 318-19 equation and the shear check of columns
- `vision.py`: runs the three vision models
- `models/`: the trained models
- `examples/`: example photos from the test set

## Credits and licences

- Example photos, and the training data of the vision models: Wang, J., *Reinforced concrete structure segmentation dataset 2119*, Mendeley Data, V1, 2026, https://doi.org/10.17632/2vkm6k4cfg.1, licence CC BY 4.0. The photos were resized.
- The detection model was trained with Ultralytics YOLO11, which has the AGPL-3.0 licence.
