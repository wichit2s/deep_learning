from django.contrib import admin
from .models import TimeseriesModel

@admin.register(TimeseriesModel)
class TimeseriesModelAdmin(admin.ModelAdmin):
    list_display = ("id", "model_type", "lookback", "hidden_size", "num_layers", "epochs", "val_loss", "mae", "create_on")
    list_filter = ("model_type",)
    search_fields = ("file_path",)
