// @ts-check
import { jsonResponse } from "./r2.mjs";

/**
 * @typedef {{
 *   ALLOW_UNAUTHENTICATED_CHECKPOINT_DOWNLOAD?: string;
 *   CF_ACCESS_TEAM_DOMAIN?: string;
 *   CF_ACCESS_AUD?: string;
 * }} AccessAuthEnv
 */

const JWKS_CACHE_TTL_MS = 10 * 60 * 1000;

/** @type {Map<string, { keys: Map<string, CryptoKey>; fetchedAt: number }>} */
const jwksCache = new Map();

/**
 * @param {string} str
 * @returns {Uint8Array<ArrayBuffer>}
 */
function base64UrlDecode(str) {
  const normalized = str.replace(/-/g, "+").replace(/_/g, "/");
  const pad = normalized.length % 4 === 0 ? "" : "=".repeat(4 - (normalized.length % 4));
  const binary = atob(normalized + pad);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

/**
 * @param {string} part
 * @returns {Record<string, unknown>}
 */
function decodeJwtJson(part) {
  return /** @type {Record<string, unknown>} */ (JSON.parse(new TextDecoder().decode(base64UrlDecode(part))));
}

/**
 * @param {string} teamDomain
 * @param {boolean} [forceRefresh]
 * @returns {Promise<Map<string, CryptoKey>>}
 */
async function fetchJwksKeys(teamDomain, forceRefresh = false) {
  const now = Date.now();
  const cached = jwksCache.get(teamDomain);
  if (!forceRefresh && cached && now - cached.fetchedAt < JWKS_CACHE_TTL_MS) {
    return cached.keys;
  }
  const resp = await fetch(`https://${teamDomain}/cdn-cgi/access/certs`, {
    headers: { accept: "application/json" },
  });
  if (!resp.ok) {
    throw new Error(`JWKS fetch failed: ${resp.status}`);
  }
  const body = /** @type {{ keys?: Array<JsonWebKey & { kid?: string }> } | null} */ (await resp.json());
  /** @type {Map<string, CryptoKey>} */
  const keys = new Map();
  if (Array.isArray(body?.keys)) {
    for (const jwk of body.keys) {
      if (jwk?.kty !== "RSA" || typeof jwk.kid !== "string" || !jwk.kid) continue;
      try {
        const cryptoKey = await crypto.subtle.importKey(
          "jwk",
          jwk,
          { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
          false,
          ["verify"],
        );
        keys.set(jwk.kid, cryptoKey);
      } catch {
        // Ignore malformed JWK entries
      }
    }
  }
  jwksCache.set(teamDomain, { keys, fetchedAt: now });
  return keys;
}

/**
 * @param {string} token
 * @param {string} teamDomain
 * @param {string} expectedAud
 * @returns {Promise<boolean>}
 */
export async function verifyAccessJwt(token, teamDomain, expectedAud) {
  const parts = token.split(".");
  if (parts.length !== 3 || parts.some((p) => !p)) return false;
  const [headerB64, payloadB64, sigB64] = parts;
  /** @type {Record<string, unknown>} */
  let header;
  /** @type {Record<string, unknown>} */
  let payload;
  /** @type {Uint8Array<ArrayBuffer>} */
  let signature;
  try {
    header = decodeJwtJson(headerB64);
    payload = decodeJwtJson(payloadB64);
    signature = base64UrlDecode(sigB64);
  } catch {
    return false;
  }
  if (header?.alg !== "RS256" || typeof header.kid !== "string" || !header.kid) {
    return false;
  }
  const expectedIssuer = `https://${teamDomain}`;
  if (payload?.iss !== expectedIssuer) return false;
  const audMatch = Array.isArray(payload.aud)
    ? payload.aud.includes(expectedAud)
    : payload.aud === expectedAud;
  if (!audMatch) return false;
  const now = Math.floor(Date.now() / 1000);
  if (typeof payload.exp !== "number" || payload.exp <= now) return false;
  if (payload.nbf !== undefined && (typeof payload.nbf !== "number" || payload.nbf > now)) {
    return false;
  }
  try {
    let keys = await fetchJwksKeys(teamDomain, false);
    let key = keys.get(header.kid);
    if (!key) {
      keys = await fetchJwksKeys(teamDomain, true);
      key = keys.get(header.kid);
    }
    if (!key) return false;
    const signedData = new TextEncoder().encode(`${headerB64}.${payloadB64}`);
    return await crypto.subtle.verify("RSASSA-PKCS1-v1_5", key, signature, signedData);
  } catch {
    return false;
  }
}

/**
 * @param {Request} request
 * @param {string} name
 * @returns {string}
 */
function readCookie(request, name) {
  const raw = request.headers.get("cookie");
  if (!raw) return "";
  for (const part of raw.split(";")) {
    const eq = part.indexOf("=");
    if (eq <= 0) continue;
    if (part.slice(0, eq).trim() === name) {
      return part.slice(eq + 1).trim();
    }
  }
  return "";
}

/**
 * @param {Request} request
 * @param {AccessAuthEnv} env
 * @returns {Promise<boolean>}
 */
export async function isAccessAuthorized(request, env) {
  if (env.ALLOW_UNAUTHENTICATED_CHECKPOINT_DOWNLOAD === "true") {
    return true;
  }
  const jwt = request.headers.get("cf-access-jwt-assertion")?.trim() || readCookie(request, "CF_Authorization");
  if (!jwt) {
    return false;
  }
  const teamDomain = env.CF_ACCESS_TEAM_DOMAIN?.trim().replace(/^https?:\/\//, "").replace(/\/+$/, "");
  const expectedAud = env.CF_ACCESS_AUD?.trim();
  if (!teamDomain || !expectedAud) {
    console.warn("Access auth denied: missing CF_ACCESS_TEAM_DOMAIN or CF_ACCESS_AUD");
    return false;
  }
  const valid = await verifyAccessJwt(jwt, teamDomain, expectedAud);
  if (!valid) {
    console.warn("Access auth denied: JWT verification failed");
  }
  return valid;
}

/**
 * @param {Request} request
 * @param {AccessAuthEnv} env
 * @returns {Promise<Response | null>}
 */
export async function requireCheckpointAccess(request, env) {
  if (await isAccessAuthorized(request, env)) {
    return null;
  }
  return jsonResponse({ error: "Cloudflare Access authentication required" }, 401);
}
