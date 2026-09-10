from django.urls import path
from .views import home, training, predict_page, train, model_list, model_detail, predict, jena_preview

urlpatterns = [
    path("", home, name="home"),
    path("training/", training, name="training"),
    path("train/", training, name="train_alias"),
    path("predict/", predict_page, name="predict"),
    path("predict/timeseries/", predict_page, name="predict_ts"),
    path("api/train", train, name="api_train"),
    path("api/jena/preview", jena_preview, name="jena_preview"),
    path("api/models", model_list, name="model_list"),
    path("api/models/<int:pk>", model_detail, name="model_detail"),
    path("api/predict", predict, name="predict"),
    # legacy aliases from wk10
    path("api/mlp/models", model_list),
    path("api/mlp/models/<int:pk>", model_detail),
]
