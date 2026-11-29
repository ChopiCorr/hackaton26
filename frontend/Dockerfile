FROM node:22-alpine AS development
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY docs/examples/minimal.bms.json /docs/examples/minimal.bms.json
COPY frontend/ ./
CMD ["npm", "run", "dev"]

FROM development AS build
RUN npm run build

FROM caddy:2-alpine
COPY frontend/Caddyfile /etc/caddy/Caddyfile
COPY --from=build /ui/dist/ /srv/public/
EXPOSE 80
