from django.urls import path
from .views import predict_page, api_predict

urlpatterns = [
    path('', predict_page, name='home'),
    path('predict/', predict_page, name='predict'),
    path('api/predict/', api_predict, name='api_predict'),
]
