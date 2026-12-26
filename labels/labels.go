// Package labels exposes the categories predicted by the pinned v10 model.
// Configuration validators can use it without linking the inference engine.
package labels

import "slices"

// WebPII labels sensitive personal data classified separately from credentials.
const WebPII = "WEB_PII_SENSITIVE"

// Order returns the v10 categories in model order. Each category has two
// consecutive tags, beginning and inside, after the initial outside tag.
func Order() [10]string {
	return [10]string{
		"CLOUD_KEY", "AI_API_KEY", "PAYMENT_SAAS_KEY", "DEV_CICD_TOKEN",
		"DB_CONNECTION_URI", "PRIVATE_KEY_MATERIAL", "AUTH_BEARER_JWT",
		"SIGNING_APP_SECRET", "GENERIC_PASSWORD_SECRET", WebPII,
	}
}

// Valid reports whether label names a model category without its BIO prefix.
func Valid(label string) bool {
	categories := Order()
	return slices.Contains(categories[:], label)
}
