from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .serializers import BookInputSerializer
from .rag_utils import extract_text_from_pdf, chunk_text, generate_summary
import os
from django.core.files.storage import default_storage
from django.conf import settings

class BookRAGAPIView(APIView):
    def post(self, request):
        serializer = BookInputSerializer(data=request.data)
        if serializer.is_valid():
            data = serializer.validated_data

            book_text = ""
            if 'pdf' in request.FILES:
                file = request.FILES['pdf']
                file_path = default_storage.save(f"uploads/{file.name}", file)
                full_path = os.path.join(settings.MEDIA_ROOT, file_path)
                book_text = extract_text_from_pdf(full_path)
            else:
                book_text = f"{data.get('name', '')} by {data.get('author', '')} in {data.get('categories', '')}"

            chunks = chunk_text(book_text)
            summary = generate_summary(chunks, data, data.get('lang', 'en'))

            # Return structured response
            response_data = {
                "book_info": {
                    "name": data.get('name', 'Unknown'),
                    "author": data.get('author', 'Unknown'),
                    "categories": data.get('categories', 'Uncategorized')
                },
                "analysis": summary
            }
            return Response(response_data)

        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
