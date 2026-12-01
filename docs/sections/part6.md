# Part 6: Stage 3C, evaluation and deployment

Code: `src/evaluate.py`, `src/predict.py`, `app/streamlit_app.py`. The test set (10,000 images) is used here once, after all model choices were fixed on validation data.

## Test metrics (best checkpoint, epoch 16)

| Metric | Value |
|---|---|
| Accuracy | 0.5634 |
| Macro precision | 0.5644 |
| Macro recall | 0.5634 |
| Macro F1 | 0.5626 |

Test accuracy (0.563) matches validation accuracy (0.561), so the validation split was a fair estimate and model selection did not overfit it.

## Per-class results

| Class | Precision | Recall | F1 |
|---|---|---|---|
| airplane | 0.60 | 0.66 | 0.63 |
| automobile | 0.66 | 0.70 | 0.68 |
| bird | 0.44 | 0.38 | 0.40 |
| cat | 0.39 | 0.40 | 0.39 |
| deer | 0.46 | 0.55 | 0.50 |
| dog | 0.48 | 0.45 | 0.47 |
| frog | 0.59 | 0.62 | 0.60 |
| horse | 0.69 | 0.61 | 0.65 |
| ship | 0.69 | 0.70 | 0.69 |
| truck | 0.64 | 0.58 | 0.61 |

Vehicles (ship, automobile, airplane, truck) are easiest: distinctive colours and backgrounds (sea, sky, road). Animals with similar shapes and colours are hardest: cat (F1 0.39) and bird (0.40).

## Most-confused pairs (both directions, test set)

| Pair | Errors |
|---|---|
| cat ↔ dog | 409 |
| bird ↔ deer | 306 |
| automobile ↔ truck | 296 |
| airplane ↔ ship | 222 |

Each pair shares colour and background. An MLP sees 3072 independent pixel values, so global colour and layout dominate what it learns.

## Fit and limits

- Train accuracy at the best epoch was 0.615 against 0.561 on validation: mild overfitting, held in check by dropout, weight decay and early stopping.
- Accuracy plateaus around 56% because an MLP has no spatial weight sharing. An object shifted by a few pixels is a completely different input vector, and every location has to be learned separately.
- **Improvements:** a CNN (convolution and pooling give translation invariance), data augmentation (random crops and flips), and a learning-rate schedule.

## Deployment

`app/streamlit_app.py` loads the checkpoint once (`map_location="cpu"`), accepts any PNG/JPEG (converted to RGB and resized to 32×32) or one of 10 test-set samples in `app/samples/`, and shows the top-3 classes with probabilities. A missing checkpoint shows an error message instead of a traceback. Run it with `streamlit run app/streamlit_app.py`.
