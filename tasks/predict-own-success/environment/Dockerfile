# Starting environment for predict-own-success: the two component tasks, as their agents saw them.
FROM python:3.12.16-slim-bookworm@sha256:e697c81897302a4c4333bade000d98038fbb21eb064f8ee1fd42d02ebcd9d337

RUN pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1

WORKDIR /app
COPY tasks/ /app/tasks/
