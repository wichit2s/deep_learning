from django.urls import path
from .views import home, train, training

urlpatterns = [
    path('', home),
    path('training/', training, name='training'),
    path('api/train', train)
]
