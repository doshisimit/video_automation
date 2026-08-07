from google.genai import client
import inspect

models = client.Client(api_key="123").models
# We'll just look at the docstring or source if we can
print(models.generate_images.__doc__)
