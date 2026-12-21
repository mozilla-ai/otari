# Data retention

Otari connects to multiple LLM providers to process inference requests. Each provider has its own policies regarding how request and response data are handled, stored, and used. Understanding these policies helps you select providers that meet your application's privacy, security, and compliance requirements.

Zero Data Retention (ZDR) means that a provider does not persist prompts or model-generated responses after processing a request. Data is processed temporarily in memory for as long as it takes to generate the response.

When evaluating a provider's data handling policies, there are three key aspects:

| Concept              | Description                                                                              |
| :------------------- | :--------------------------------------------------------------------------------------- |
| **Data retention**   | Whether prompts and responses are stored after processing, and for how long.             |
| **Model training**   | Whether request and response data can be used to train or improve models.                |
| **Metadata logging** | Whether operational data, such as timestamps, token usage, and request IDs, is retained. |

## Provider data retention policies

The following table summarizes the retention classifications of providers supported by Otari.

| Provider       | Data retention | Model training | Processing location | Privacy Policy                                                        | Terms of Service | Models |
| :------------- | :------------- | :------------- | :------------------------------ |:-------------------------------------------------------------------- | :----- | :----- |
| Amazon Bedrock | Zero retention | No             | United States                   | [Privacy](https://docs.aws.amazon.com/bedrock/latest/userguide/data-protection.html) |[Terms](https://aws.amazon.com/service-terms/)     | 66 |
| DeepInfra      | Zero retention | No             | United States                   |[Privacy](https://deepinfra.com/privacy)                              | [Terms](https://deepinfra.com/terms)    | 146 |
| Fireworks AI   | Zero retention | No             | United States                   | [Privacy](https://fireworks.ai/privacy-policy)                        | [Terms](https://cdn.sanity.io/files/pv37i0yn/production/60909f1a2f0cae74deb6ba7fc0f6eda8ab3bac4b.pdf)     | 61 |
| Mistral AI     | Zero retention | No             | France                          |[Privacy](https://legal.mistral.ai/terms/get-started/#privacy-policy) | [Terms](https://legal.mistral.ai/terms/eu-consumers-terms-of-service/?lang=en)     | 40 |
| Nebius         | Zero retention | No             | United States, Europe           |[Privacy](https://docs.nebius.com/legal/privacy)                      | [Terms](https://docs.nebius.com/legal/service-terms)     | 25 |
| OVH Cloud      | Zero retention | No             | France                          |[Privacy](https://us.ovhcloud.com/legal/privacy-policy/)              | [Terms](https://us.ovhcloud.com/legal/terms-of-service/)     | 27 |
| Tinfoil        | Zero retention | No             | Secure Enclave Processing       |[Privacy](https://tinfoil.sh/privacy)                        | [Terms](https://tinfoil.sh/terms)     | 12 |
| Together AI    | Zero retention | No             | United States                   |[Privacy](https://www.together.ai/privacy)                            | [Terms](https://www.together.ai/terms-of-service)     | 85 |
| TokenHub       | Zero retention | No             | United States, Singapore, China |[Privacy](https://tokenhub.com/privacy-policy)                        | [Terms](https://www.tencentcloud.com/en/document/product/301/78869)     | 65 |
| Verda          | Zero retention | No             | Europe                          |[Privacy](https://verda.com/privacy-policy)                        | [Terms](https://verda.com/terms-and-conditions)         | 4 |


Regarding metadata logging, note that even when Zero Data Retention is enabled, providers may retain operational metadata for monitoring, security, and compliance. This data may include timestamps, token counts, request identifiers, and usage statistics, but should not include prompt or response content under the applicable ZDR policy.

For more information about the use of third parties, please refer to our [Privacy Policy](https://otari.ai/privacy).
