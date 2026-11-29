# CardioLens AI Next.js Frontend (Independently Deployable)
FROM node:22-alpine AS deps
WORKDIR /app
COPY frontend/package.json ./
RUN npm install

FROM node:22-alpine AS builder
WORKDIR /app
ARG NEXT_PUBLIC_CARDIOLENS_API_URL=http://127.0.0.1:8000
ENV NEXT_PUBLIC_CARDIOLENS_API_URL=${NEXT_PUBLIC_CARDIOLENS_API_URL} \
    NEXT_TELEMETRY_DISABLED=1
COPY --from=deps /app/node_modules ./node_modules
COPY frontend/ ./
RUN npm run build

FROM node:22-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1
COPY --from=builder /app ./
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD wget -qO- http://127.0.0.1:3000/ >/dev/null || exit 1

CMD ["npm", "run", "start"]
