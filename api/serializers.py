from rest_framework import serializers

class BookInputSerializer(serializers.Serializer):
    name = serializers.CharField(required=False)
    author = serializers.CharField(required=False)
    categories = serializers.CharField(required=False)
    pdf = serializers.FileField(required=False)
    lang = serializers.ChoiceField(choices=['en', 'ar'], default='en')
