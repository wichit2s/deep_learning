from django.db import models


class TimeseriesModel(models.Model):
    """Persisted Jena Climate timeseries model (RNN/LSTM/GRU).

    Stores hyperparameters + artifact path + metrics.
    Artifact is a torch.save payload: {"state_dict": ..., "meta": {...}, "scaler": {...}}
    """

    class ModelType(models.TextChoices):
        RNN = "rnn", "RNN"
        LSTM = "lstm", "LSTM"
        GRU = "gru", "GRU"

    model_type = models.CharField(
        max_length=8,
        choices=ModelType.choices,
        default=ModelType.LSTM,
        help_text="RNN/LSTM/GRU",
    )
    lookback = models.IntegerField(default=60, help_text="Window size (steps) used as input.")
    hidden_size = models.IntegerField(default=64, help_text="Hidden size.")
    num_layers = models.IntegerField(default=2, help_text="Number of stacked recurrent layers.")
    output_size = models.IntegerField(default=1)
    epochs = models.IntegerField(default=20)
    learning_rate = models.FloatField(default=0.001)
    batch_size = models.IntegerField(default=256)
    train_size = models.IntegerField(default=200000, help_text="Number of scaled points used for train split.")

    file_path = models.CharField(max_length=512, blank=True, default="")

    train_loss = models.FloatField(null=True, blank=True)
    val_loss = models.FloatField(null=True, blank=True)
    mae = models.FloatField(null=True, blank=True, help_text="MAE on holdout (degC after denormalize).")

    create_on = models.DateTimeField(auto_now_add=True)
    update_on = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-create_on"]
        verbose_name = "Timeseries model"
        verbose_name_plural = "Timeseries models"

    def __str__(self) -> str:
        return f"TS#{self.pk} {self.model_type} lb={self.lookback} h={self.hidden_size}x{self.num_layers} ep={self.epochs}"

    @property
    def display_name(self) -> str:
        return f"{self.model_type.upper()}({self.hidden_size},{self.num_layers}) lb={self.lookback}"
