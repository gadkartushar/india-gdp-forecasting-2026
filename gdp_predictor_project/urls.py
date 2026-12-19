from django.urls import include, path

urlpatterns = [path("", include("gdp_predictor.urls"))]
