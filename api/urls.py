from django.urls import path
from .views import BookRAGAPIView

urlpatterns = [
    path('process-book/', BookRAGAPIView.as_view(), name='process-book')
]
