# Changelog

All notable changes to Otari will be documented in this file.

The format follows [Conventional Commits](https://www.conventionalcommits.org/).

## [0.86.1](https://github.com/mozilla-ai/otari/releases/tag/v0.86.1) - 2026-12-31



### Bug Fixes

- Bound the size and time of input read from callers and upstreams in [#4386](https://github.com/mozilla-ai/otari/pull/4386) by [@jigjigjig](https://github.com/jigjigjig) ([`3324c81`](https://github.com/mozilla-ai/otari/commit/3324c818668e79c882dd3b794c7432ce5d8422fb))
- **billing:** Count every batch choice and check every tool call in [#4391](https://github.com/mozilla-ai/otari/pull/4391) by [@jigjigjig](https://github.com/jigjigjig) ([`e7cd49b`](https://github.com/mozilla-ai/otari/commit/e7cd49bc3cd149dc2206b66379a08712dbdf2c14))
- **auth:** Apply key and account state on every path in [#4394](https://github.com/mozilla-ai/otari/pull/4394) by [@jigjigjig](https://github.com/jigjigjig) ([`5b5e575`](https://github.com/mozilla-ai/otari/commit/5b5e575415a01b58a1feccba076ac90322c078f6))
- **web:** Stop budgets, limits and routing from saving or showing the wrong thing in [#4402](https://github.com/mozilla-ai/otari/pull/4402) by [@jigjigjig](https://github.com/jigjigjig) ([`a983f3e`](https://github.com/mozilla-ai/otari/commit/a983f3ee00314de194f70522af73f12ce2b7e59d))
- **providers:** Keep model refreshes, slugs and settings right when changes overlap in [#4399](https://github.com/mozilla-ai/otari/pull/4399) by [@jigjigjig](https://github.com/jigjigjig) ([`a7dcca0`](https://github.com/mozilla-ai/otari/commit/a7dcca00665b4cf49155908a37efca3151331dda))
- **api:** Correct who a request bills, who may call each route, and the docs links in [#4404](https://github.com/mozilla-ai/otari/pull/4404) by [@jigjigjig](https://github.com/jigjigjig) ([`49a04cd`](https://github.com/mozilla-ai/otari/commit/49a04cdc82bada0ed1ad41fa228b9e6480888b0d))
- **gateway:** Report failed writes and bad addresses, and keep key lists, health checks and replays consistent in [#4403](https://github.com/mozilla-ai/otari/pull/4403) by [@jigjigjig](https://github.com/jigjigjig) ([`f1826fd`](https://github.com/mozilla-ai/otari/commit/f1826fd006b82d0adc4f13f04da6c4f5af0605f7))
- **web:** Keep typed work in dialogs, and correct filters, charts and panels in [#4406](https://github.com/mozilla-ai/otari/pull/4406) by [@jigjigjig](https://github.com/jigjigjig) ([`735ed6f`](https://github.com/mozilla-ai/otari/commit/735ed6fa7d81c018ab40ac8f0fd282613af64684))
- **cli:** Keep keys and hooks right when a step fails in [#4408](https://github.com/mozilla-ai/otari/pull/4408) by [@jigjigjig](https://github.com/jigjigjig) ([`7e8a11e`](https://github.com/mozilla-ai/otari/commit/7e8a11e1b771ec53d274da4bbfee42ce7368fb40))
- **web:** Fix playground sending, rating and trace reading in [#4419](https://github.com/mozilla-ai/otari/pull/4419) by [@jigjigjig](https://github.com/jigjigjig) ([`9fc7474`](https://github.com/mozilla-ai/otari/commit/9fc7474c57d71381aaf27ee41b9797dc494927e9))
- **activity:** Record a request a guardrail refuses in [#4418](https://github.com/mozilla-ai/otari/pull/4418) by [@jigjigjig](https://github.com/jigjigjig) ([`140826c`](https://github.com/mozilla-ai/otari/commit/140826c539b688beb0d2c8a6f272ea540b0ae676))
- **web:** Keep tool policies and guardrail arguments when saving in [#4422](https://github.com/mozilla-ai/otari/pull/4422) by [@jigjigjig](https://github.com/jigjigjig) ([`b65e4b7`](https://github.com/mozilla-ai/otari/commit/b65e4b76c4ed30f9b1105cb137ceb520decdab74))
- **routing:** Serve a Bedrock request without a sampling setting the model refuses in [#4423](https://github.com/mozilla-ai/otari/pull/4423) by [@jigjigjig](https://github.com/jigjigjig) ([`69a2d6e`](https://github.com/mozilla-ai/otari/commit/69a2d6ec6837b59cb8268762e2b5eb8f6be4b4cf))
- **responses:** Keep interleaved parallel tool calls in one assistant turn in [#4409](https://github.com/mozilla-ai/otari/pull/4409) by [@zuromu](https://github.com/zuromu) ([`cae6315`](https://github.com/mozilla-ai/otari/commit/cae6315552484a814e1618dfd7c2c5af0bccb3e1))
- **web:** Keep provider, price and member edits current in [#4426](https://github.com/mozilla-ai/otari/pull/4426) by [@jigjigjig](https://github.com/jigjigjig) ([`b9b8f08`](https://github.com/mozilla-ai/otari/commit/b9b8f0816572072ae44edb9b02b6ab60c4538a55))
- **catalog:** Resolve a vendor's model id whose version is written with a dash in [#4424](https://github.com/mozilla-ai/otari/pull/4424) by [@jigjigjig](https://github.com/jigjigjig) ([`506222e`](https://github.com/mozilla-ai/otari/commit/506222edef94e94f37fbf3a1fd9b8755e7b1a264))
- **routing:** Answer 400, not a retryable 502, when a refused request has no candidate left in [#4425](https://github.com/mozilla-ai/otari/pull/4425) by [@jigjigjig](https://github.com/jigjigjig) ([`b25c05d`](https://github.com/mozilla-ai/otari/commit/b25c05d6860abb7e6d815c980ab4cf5c850c165e))



### New Contributors

- [@zuromu](https://github.com/zuromu) made their first contribution in [#4409](https://github.com/mozilla-ai/otari/pull/4409)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.86.0...v0.86.1
## [0.86.0](https://github.com/mozilla-ai/otari/releases/tag/v0.86.0) - 2026-12-30



### Bug Fixes

- **deps:** Clear the wcmatch ReDoS advisory and accept pillow's unpatched ImageMath one in [#4343](https://github.com/mozilla-ai/otari/pull/4343) by [@daavoo](https://github.com/daavoo) ([`0558d05`](https://github.com/mozilla-ai/otari/commit/0558d05520332824beacc1747f28e15af64dd62f))
- **responses:** Read OpenAI's web search count beside usage in [#4096](https://github.com/mozilla-ai/otari/pull/4096) by [@abu-tahir-0](https://github.com/abu-tahir-0) ([`f832f1a`](https://github.com/mozilla-ai/otari/commit/f832f1af9368bc9c28d69c44841d6c551639befc))
- **tinfoil:** Bill Tinfoil's web search as a provider search, once per request in [#3968](https://github.com/mozilla-ai/otari/pull/3968) by [@agpituk](https://github.com/agpituk) ([`87eb234`](https://github.com/mozilla-ai/otari/commit/87eb234b4a3b160fce6317c5a3475aa9d6f1ce65))
- **traces:** Show token cost breakdowns for gateway sessions in [#4333](https://github.com/mozilla-ai/otari/pull/4333) by [@bdprk](https://github.com/bdprk) ([`c7812a9`](https://github.com/mozilla-ai/otari/commit/c7812a95412081c9b69a6b550656a2e74e7c20ed))
- **traces:** Split Tinfoil request costs by token in [#4351](https://github.com/mozilla-ai/otari/pull/4351) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`88b61fd`](https://github.com/mozilla-ai/otari/commit/88b61fd63ff8552d41baa682698c354e3e5b8beb))
- **traces:** Preserve unreported cache reads on gateway spans in [#4315](https://github.com/mozilla-ai/otari/pull/4315) by [@Engsam1990](https://github.com/Engsam1990) ([`073c4f5`](https://github.com/mozilla-ai/otari/commit/073c4f5a78ea65de168387b341e83aaf240cfb33))
- **usage:** Read time bounds in UTC and refuse filters a bulk change ignores in [#4373](https://github.com/mozilla-ai/otari/pull/4373) by [@jigjigjig](https://github.com/jigjigjig) ([`afa0bac`](https://github.com/mozilla-ai/otari/commit/afa0bacd82346d718592555a5e4a0cca2246d584))
- **budgets:** Release holds when a request ends early in [#4371](https://github.com/mozilla-ai/otari/pull/4371) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`580994b`](https://github.com/mozilla-ai/otari/commit/580994b3e9f394e4a90fd79ee40ea70732591586))
- **organizations:** Let an admin change a guardrail or SSO connection that stopped working in [#4378](https://github.com/mozilla-ai/otari/pull/4378) by [@jigjigjig](https://github.com/jigjigjig) ([`859318b`](https://github.com/mozilla-ai/otari/commit/859318bfa193479c5db335b6c1e4c3e22be3be2c))
- **budgets:** Settle holds when a request fails or is cancelled part way in [#4375](https://github.com/mozilla-ai/otari/pull/4375) by [@jigjigjig](https://github.com/jigjigjig) ([`7c90d44`](https://github.com/mozilla-ai/otari/commit/7c90d44b834a45cbf426606bc09f0ae4cb084ca8))
- **responses:** Keep the caller's tool calls and never repeat streamed text in [#4381](https://github.com/mozilla-ai/otari/pull/4381) by [@jigjigjig](https://github.com/jigjigjig) ([`b974300`](https://github.com/mozilla-ai/otari/commit/b9743007b8e2b6708ab961f67cef80a342bad34e))


### Features

- **web:** Add a new Activity page to try, behind the N key in [#4289](https://github.com/mozilla-ai/otari/pull/4289) by [@jigjigjig](https://github.com/jigjigjig) ([`97ea8e4`](https://github.com/mozilla-ai/otari/commit/97ea8e4ef5336cd5b2510f54c1e4be2b31e7cb34))
- **cli:** Add migration readiness check to otari migrate in [#4084](https://github.com/mozilla-ai/otari/pull/4084) by [@daavoo](https://github.com/daavoo) ([`cd7a1b6`](https://github.com/mozilla-ai/otari/commit/cd7a1b6ab52143a84b1202159a81b8f2266282cc))
- **vector-stores:** Let a file be ready in two indexes in [#4346](https://github.com/mozilla-ai/otari/pull/4346) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`0c2d7d5`](https://github.com/mozilla-ai/otari/commit/0c2d7d5f573d9de0b23116d5e65d4f80753adaf0))
- **vector-stores:** Add Pinecone as a vector database in [#4350](https://github.com/mozilla-ai/otari/pull/4350) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`ee407cb`](https://github.com/mozilla-ai/otari/commit/ee407cb64c3945e590107b6ed19e7a1c4ee98a13))
- **vector-stores:** Connect PostgreSQL with pgvector in [#4349](https://github.com/mozilla-ai/otari/pull/4349) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`3f766d7`](https://github.com/mozilla-ai/otari/commit/3f766d73b63fb100d02f6b39c74efda204953410))
- **vector-stores:** Add the engine that re-indexes a store in [#4352](https://github.com/mozilla-ai/otari/pull/4352) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`0122031`](https://github.com/mozilla-ai/otari/commit/012203111d653244fc5db1b8f22c1ba3ab2d7cff))
- **vector-stores:** Add the routes that re-index a store in [#4359](https://github.com/mozilla-ai/otari/pull/4359) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`5faca7e`](https://github.com/mozilla-ai/otari/commit/5faca7e0db6389739a6c5f09ae9cc00edfd3369c))
- **vector-stores:** Go back to the index a re-index left in [#4361](https://github.com/mozilla-ai/otari/pull/4361) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`741cac0`](https://github.com/mozilla-ai/otari/commit/741cac09d183e8a50e48da35971237f316e41e58))
- **web:** Search every setting from the settings sidebar in [#4362](https://github.com/mozilla-ai/otari/pull/4362) by [@jigjigjig](https://github.com/jigjigjig) ([`5dd9bb2`](https://github.com/mozilla-ai/otari/commit/5dd9bb2c5f1816bb17ea149a6ed2f0636076de53))
- **vector-stores:** Re-index every store of a workspace in [#4360](https://github.com/mozilla-ai/otari/pull/4360) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`5bc1187`](https://github.com/mozilla-ai/otari/commit/5bc1187031b49917efc6c61ff7517ea68acb429f))
- **web:** Show each session's size and work on the new Activity page, and model time in hours in [#4364](https://github.com/mozilla-ai/otari/pull/4364) by [@jigjigjig](https://github.com/jigjigjig) ([`6b0585c`](https://github.com/mozilla-ai/otari/commit/6b0585cc1a836d8d425b846da1e355927d690814))



### New Contributors

- [@bdprk](https://github.com/bdprk) made their first contribution in [#4333](https://github.com/mozilla-ai/otari/pull/4333)
- [@abu-tahir-0](https://github.com/abu-tahir-0) made their first contribution in [#4096](https://github.com/mozilla-ai/otari/pull/4096)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.85.0...v0.86.0
## [0.85.0](https://github.com/mozilla-ai/otari/releases/tag/v0.85.0) - 2026-12-26



### Bug Fixes

- **cli:** Start coding tools on DeepSeek V4 Flash instead of qwen3-coder in [#4287](https://github.com/mozilla-ai/otari/pull/4287) by [@jigjigjig](https://github.com/jigjigjig) ([`3567416`](https://github.com/mozilla-ai/otari/commit/3567416b534f1f746c133e2e7c9d54eaba71baf6))
- **hook:** Check an edit outside the session's cwd repository against its own repository in [#3761](https://github.com/mozilla-ai/otari/pull/3761) by [@pcbeingused33](https://github.com/pcbeingused33) ([`09b7551`](https://github.com/mozilla-ai/otari/commit/09b75513b00febe7931e2d5502efb1d7d641a03e))
- **files:** Forward images to Mistral 5 Flash and Nano in [#4290](https://github.com/mozilla-ai/otari/pull/4290) by [@Honorllq](https://github.com/Honorllq) ([`7925b9b`](https://github.com/mozilla-ai/otari/commit/7925b9b96cc3c9a861f227a10b1a0ee3375622b9))
- **cli:** Keep a budget saved while an older read was on its way by [@jigjigjig](https://github.com/jigjigjig) ([`e1680d7`](https://github.com/mozilla-ai/otari/commit/e1680d7c1c87fa8902ff9e9eec68a1bcc0600c52))
- **cli:** Save a budget whose old state was pruned during the read in [#4306](https://github.com/mozilla-ai/otari/pull/4306) by [@jigjigjig](https://github.com/jigjigjig) ([`0ef2a62`](https://github.com/mozilla-ai/otari/commit/0ef2a62a313ae6467c2d2230285ecd70b95c6a1b))
- **activity:** Record a request refused for a tool its key has no scope for by [@jigjigjig](https://github.com/jigjigjig) ([`0aaa1b7`](https://github.com/mozilla-ai/otari/commit/0aaa1b75c87e0f650a8ed8eea398f48e282f2632))
- **activity:** Bound the scope refusal rows without spending the owner's quota by [@jigjigjig](https://github.com/jigjigjig) ([`90a6582`](https://github.com/mozilla-ai/otari/commit/90a658223762684419d1616f78635202534e2f60))
- **activity:** Record every tool-scope refusal and name it in the dashboard by [@jigjigjig](https://github.com/jigjigjig) ([`d50a52c`](https://github.com/mozilla-ai/otari/commit/d50a52cde7f15f81ecb898e029023b8e36f273b3))
- **dashboard:** Tell a person how to fix a key missing a scope in [#4322](https://github.com/mozilla-ai/otari/pull/4322) by [@jigjigjig](https://github.com/jigjigjig) ([`43968c5`](https://github.com/mozilla-ai/otari/commit/43968c50efa33dd2842d72f7127ef3491b86960a))
- **inference:** Send an endpoint's requests only to providers that have it by [@jigjigjig](https://github.com/jigjigjig) ([`2df937a`](https://github.com/mozilla-ai/otari/commit/2df937a5fe0e61942f1c462b99486fc6c22202ca))
- **inference:** Hide the provider behind an alias, name the refusal, and respect the key's models by [@jigjigjig](https://github.com/jigjigjig) ([`a94b68f`](https://github.com/mozilla-ai/otari/commit/a94b68f0f95d3e056b94068ea0f9cb1e8b78d0ce))
- **inference:** Judge the serving provider and the key's current models by [@jigjigjig](https://github.com/jigjigjig) ([`8a4c0e3`](https://github.com/mozilla-ai/otari/commit/8a4c0e3444fb32e2fe94993dc19748f27ecc28a1))
- **inference:** Refund the reservation when the hosted lookup is canceled by [@jigjigjig](https://github.com/jigjigjig) ([`3f17d38`](https://github.com/mozilla-ai/otari/commit/3f17d38c0526bc37f667560e127361f91fd0b827))
- **inference:** Leave a failed hosted lookup's refusal to the dispatch and keep the key readable in [#4321](https://github.com/mozilla-ai/otari/pull/4321) by [@jigjigjig](https://github.com/jigjigjig) ([`01f1dee`](https://github.com/mozilla-ai/otari/commit/01f1deefa95fe8aecf3fe874f819972f310b3184))
- **auth:** Write last_used_at off the request path so a cold-key burst cannot exhaust the pool by [@jigjigjig](https://github.com/jigjigjig) ([`083d581`](https://github.com/mozilla-ai/otari/commit/083d58103dd708d201abf8c1fd398af37dcd9295))
- **auth:** Clear a use recorded during a key rotation, and track last_used_at writes by secret by [@jigjigjig](https://github.com/jigjigjig) ([`dd06e5a`](https://github.com/mozilla-ai/otari/commit/dd06e5a85277eb33b457e89d69c18f42ea3d2bcb))
- **models:** Share one listing between an API key's parallel callers by [@jigjigjig](https://github.com/jigjigjig) ([`e5cb903`](https://github.com/mozilla-ai/otari/commit/e5cb903d4909f1970018f2e06a6eb46ceb2244e3))
- **models:** Keep a slow provider and one key's provider values from holding up other listings by [@jigjigjig](https://github.com/jigjigjig) ([`36d249f`](https://github.com/mozilla-ai/otari/commit/36d249f05e677836c9d0b8a13b055ab40ffbb192))
- **models:** Bound a listing build's wait and keep a slow provider read off its key's lock by [@jigjigjig](https://github.com/jigjigjig) ([`2cc5f09`](https://github.com/mozilla-ai/otari/commit/2cc5f093335ab618bd0099be31c97d3dfcfa9450))
- **models:** Keep the listing's time limit apart from the pool timeout in [#4323](https://github.com/mozilla-ai/otari/pull/4323) by [@jigjigjig](https://github.com/jigjigjig) ([`43ebe4c`](https://github.com/mozilla-ai/otari/commit/43ebe4c3ac6df5b224fca94f4098ab8915e54135))


### Features

- **tools:** Add the search trace schema and its builder in [#4254](https://github.com/mozilla-ai/otari/pull/4254) by [@aittalam](https://github.com/aittalam) ([`d4b3beb`](https://github.com/mozilla-ai/otari/commit/d4b3beb672a41e71d81a01518566b79f90cd7b18))


### Performance

- **catalog:** Read only the workspaces a background refresh needs in [#4293](https://github.com/mozilla-ai/otari/pull/4293) by [@jigjigjig](https://github.com/jigjigjig) ([`e60f3e5`](https://github.com/mozilla-ai/otari/commit/e60f3e5178d1e79e11f8eb6c88b336917bb0bf15))
- **api:** Encode openapi.json once in [#4297](https://github.com/mozilla-ai/otari/pull/4297) by [@jigjigjig](https://github.com/jigjigjig) ([`bb11fce`](https://github.com/mozilla-ai/otari/commit/bb11fceefb56e24685fe12da60d5bf2f6205f628))
- **core:** Keep startup data out of full garbage collections in [#4295](https://github.com/mozilla-ai/otari/pull/4295) by [@jigjigjig](https://github.com/jigjigjig) ([`d721ac4`](https://github.com/mozilla-ai/otari/commit/d721ac4a3fdc8f68c52548503ccabc71e63bdefc))
- **catalog:** Rebuild only the organization views that changed in [#4294](https://github.com/mozilla-ai/otari/pull/4294) by [@jigjigjig](https://github.com/jigjigjig) ([`624ac9e`](https://github.com/mozilla-ai/otari/commit/624ac9e0ef82934de522024796cec0bc731db765))
- **vector-stores:** Look for work less often while idle in [#4296](https://github.com/mozilla-ai/otari/pull/4296) by [@jigjigjig](https://github.com/jigjigjig) ([`2901495`](https://github.com/mozilla-ai/otari/commit/29014950716b9fe2eae6da197823f6b5b183ae65))
- **web:** Open sidebar pages without waiting on code or data in [#4313](https://github.com/mozilla-ai/otari/pull/4313) by [@jigjigjig](https://github.com/jigjigjig) ([`ef8962a`](https://github.com/mozilla-ai/otari/commit/ef8962aec570f4979626eb64668f7968cdcc73a2))



### New Contributors

- [@Honorllq](https://github.com/Honorllq) made their first contribution in [#4290](https://github.com/mozilla-ai/otari/pull/4290)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.84.0...v0.85.0
## [0.84.0](https://github.com/mozilla-ai/otari/releases/tag/v0.84.0) - 2026-12-23



### Bug Fixes

- **dashboard:** Keep the trace tree scrollbar clear of the resize handle in [#4213](https://github.com/mozilla-ai/otari/pull/4213) by [@Engsam1990](https://github.com/Engsam1990) ([`2ed2e49`](https://github.com/mozilla-ai/otari/commit/2ed2e49fecd88d3ddf1f182bafc9cf1caaf99563))
- **deps:** Move pnpm, parse5 and es-toolkit past their advisories in [#4282](https://github.com/mozilla-ai/otari/pull/4282) by [@jigjigjig](https://github.com/jigjigjig) ([`23033b5`](https://github.com/mozilla-ai/otari/commit/23033b5aab958fbf6150b5038a8846083b8f73e2))


### Features

- **vector-stores:** Add otari worker and queue metrics in [#4274](https://github.com/mozilla-ai/otari/pull/4274) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`2c8d845`](https://github.com/mozilla-ai/otari/commit/2c8d8450bb642679b2b2c1f508ff0d2828773560))
- **web:** One set of line rules for every page, checked in CI in [#4281](https://github.com/mozilla-ai/otari/pull/4281) by [@jigjigjig](https://github.com/jigjigjig) ([`a71bf76`](https://github.com/mozilla-ai/otari/commit/a71bf76c0467a9c1255415c91f58399b214ac3a6))



### New Contributors

- [@Engsam1990](https://github.com/Engsam1990) made their first contribution in [#4213](https://github.com/mozilla-ai/otari/pull/4213)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.83.0...v0.84.0
## [0.83.0](https://github.com/mozilla-ai/otari/releases/tag/v0.83.0) - 2026-12-22



### Bug Fixes

- Add date and message id headers to outgoing mail in [#3802](https://github.com/mozilla-ai/otari/pull/3802) by [@tobadaniel](https://github.com/tobadaniel) ([`a360951`](https://github.com/mozilla-ai/otari/commit/a360951158b5518c84e6128c05da4ae8ee15ba85))
- **budgets:** Read a user's ended period as unspent in routing conditions in [#3847](https://github.com/mozilla-ai/otari/pull/3847) by [@pcbeingused33](https://github.com/pcbeingused33) ([`f391093`](https://github.com/mozilla-ai/otari/commit/f3910933149afc3566579ce157f196a190dae926))
- **search-tools:** Cap stored listings at 1,000 per kind by [@bergercookie](https://github.com/bergercookie) ([`4683077`](https://github.com/mozilla-ai/otari/commit/4683077c7bd02078b125db6964876367a499d97a))
- **search-tools:** Cap names in startup warnings by [@bergercookie](https://github.com/bergercookie) ([`be1c37e`](https://github.com/mozilla-ai/otari/commit/be1c37e5ddb60f08b37a8df18d68045393f7f322))
- **search-tools:** Keep listing shadowing consistent by [@bergercookie](https://github.com/bergercookie) ([`37bd1d8`](https://github.com/mozilla-ai/otari/commit/37bd1d8864c279cb0b8aa6c07feda1483aa12578))
- **dashboard:** Preserve tool dialog during refresh by [@bergercookie](https://github.com/bergercookie) ([`1341818`](https://github.com/mozilla-ai/otari/commit/1341818ffab7e0c5822b55f42a577391fef7ffc8))
- **dashboard:** Scope tool dialog inventory loads by [@bergercookie](https://github.com/bergercookie) ([`fe10a6b`](https://github.com/mozilla-ai/otari/commit/fe10a6b2aa5fdd5366a81ffb5a5a22eb0bb71d7c))
- **dashboard:** Use config from the final tool page by [@bergercookie](https://github.com/bergercookie) ([`c0b1711`](https://github.com/mozilla-ai/otari/commit/c0b1711a553ca45713091641daa36d25988b7511))
- **routing:** Serve a request without its reasoning level when the provider takes none in [#4271](https://github.com/mozilla-ai/otari/pull/4271) by [@jigjigjig](https://github.com/jigjigjig) ([`f5c3ec2`](https://github.com/mozilla-ai/otari/commit/f5c3ec2aa4d81fc66e7e4d8e78b3fc62ce4862d1))


### Features

- **web:** Choose light or dark on the Account settings page in [#4266](https://github.com/mozilla-ai/otari/pull/4266) by [@jigjigjig](https://github.com/jigjigjig) ([`0e661a0`](https://github.com/mozilla-ai/otari/commit/0e661a06e4c5b47670a14b0e10a9055df6f6f7ff))
- **search-tools:** Paginate stored tool listings by [@bergercookie](https://github.com/bergercookie) ([`4c43493`](https://github.com/mozilla-ai/otari/commit/4c43493f6f7c55ff08618f93c15dd3d0381a0d04))
- **dashboard:** Paginate web search and fetch tool tables by [@bergercookie](https://github.com/bergercookie) ([`8ea787c`](https://github.com/mozilla-ai/otari/commit/8ea787c507fce2d482ead6e5b53bedbb6a098adf))
- **web:** Put every setting behind one Settings row in [#4268](https://github.com/mozilla-ai/otari/pull/4268) by [@jigjigjig](https://github.com/jigjigjig) ([`81dff0b`](https://github.com/mozilla-ai/otari/commit/81dff0b56c8464003764ddafd73b2a97e6abbb8f))
- **guardrails:** Restrict providers and model makers by org and workspace in [#4248](https://github.com/mozilla-ai/otari/pull/4248) by [@jigjigjig](https://github.com/jigjigjig) ([`4eb1619`](https://github.com/mozilla-ai/otari/commit/4eb16190a747256245e631e3395ac1d8794f2a3a))
- **setup:** Start coding tools on a model your own provider key serves in [#4267](https://github.com/mozilla-ai/otari/pull/4267) by [@jigjigjig](https://github.com/jigjigjig) ([`338cab7`](https://github.com/mozilla-ai/otari/commit/338cab78c74a0cb7c5ec2bc1448670ce2b27ea30))
- **traces:** Show prompt cache usage by model call in [#4262](https://github.com/mozilla-ai/otari/pull/4262) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`00656db`](https://github.com/mozilla-ai/otari/commit/00656db0976d50eae2e9ec400f84999ff3148174))
- **guardrails:** Ask before switching restriction mode clears saved lists in [#4272](https://github.com/mozilla-ai/otari/pull/4272) by [@jigjigjig](https://github.com/jigjigjig) ([`872bf2d`](https://github.com/mozilla-ai/otari/commit/872bf2dc59e40d76412008e527e9a55abfa41837))
- **web:** Give the organization's Model & provider access its own Settings row in [#4273](https://github.com/mozilla-ai/otari/pull/4273) by [@jigjigjig](https://github.com/jigjigjig) ([`c292252`](https://github.com/mozilla-ai/otari/commit/c29225278adaf4c273e20254f5e9c1220b2cc390))



### New Contributors

- [@bergercookie](https://github.com/bergercookie) made their first contribution in [#4122](https://github.com/mozilla-ai/otari/pull/4122)
- [@tobadaniel](https://github.com/tobadaniel) made their first contribution in [#3802](https://github.com/mozilla-ai/otari/pull/3802)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.82.0...v0.83.0
## [0.82.0](https://github.com/mozilla-ai/otari/releases/tag/v0.82.0) - 2026-12-22



### Bug Fixes

- **usage:** Address rollup summary review findings by [@daavoo](https://github.com/daavoo) ([`bb9f6ee`](https://github.com/mozilla-ai/otari/commit/bb9f6eef43762a27f22dd6754ef65f2e868e28c6))
- **loadtest:** Retry stalled rollup backfill until oldest hour is covered by [@daavoo](https://github.com/daavoo) ([`c45cd29`](https://github.com/mozilla-ai/otari/commit/c45cd293a7832c7cfe8a3b56714f9a033f957a6f))
- **usage:** Bound folded rollup groups, lock seed reset, and fix vacuous tests in [#4107](https://github.com/mozilla-ai/otari/pull/4107) by [@daavoo](https://github.com/daavoo) ([`6a3b896`](https://github.com/mozilla-ai/otari/commit/6a3b896568b7bfb5c19e87f313f7823db2f0128f))
- **traces:** Send an unpaid plan renewal to the card, not to waiting in [#4264](https://github.com/mozilla-ai/otari/pull/4264) by [@jigjigjig](https://github.com/jigjigjig) ([`41b8fb8`](https://github.com/mozilla-ai/otari/commit/41b8fb81e6ab3e73ea0ea934cc4ae763a1286c32))


### Features

- **traces:** Show and sort sessions by span count in [#4250](https://github.com/mozilla-ai/otari/pull/4250) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`e6e0157`](https://github.com/mozilla-ai/otari/commit/e6e0157171476d3be997503d8962e90824f9c61b))
- **vector-stores:** Delete removed files' chunks in the background in [#4251](https://github.com/mozilla-ai/otari/pull/4251) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`69d10b1`](https://github.com/mozilla-ai/otari/commit/69d10b179558ff5813736d0d18f8ed913ace2e0f))
- **audit:** Record who changed audited settings in an admin audit log in [#4130](https://github.com/mozilla-ai/otari/pull/4130) by [@daavoo](https://github.com/daavoo) ([`6ba7e0e`](https://github.com/mozilla-ai/otari/commit/6ba7e0e656b4f2e1697e1c44c6304ae3292f564f))
- **BREAKING:** **web:** Support separate plan and balance figures on Activity in [#4247](https://github.com/mozilla-ai/otari/pull/4247) by [@jigjigjig](https://github.com/jigjigjig) ([`31384fc`](https://github.com/mozilla-ai/otari/commit/31384fc29b413f5b3c637771b8b248e1865e090d))
- **traces:** Show fallback costs and explain failed and recovered requests in [#4249](https://github.com/mozilla-ai/otari/pull/4249) by [@jigjigjig](https://github.com/jigjigjig) ([`8406ce5`](https://github.com/mozilla-ai/otari/commit/8406ce5a6816754ea3f5138a782fe8a89f08e0fa))


### Other

- Update zdr.md by [@ssaantunes](https://github.com/ssaantunes) ([`281fec6`](https://github.com/mozilla-ai/otari/commit/281fec6237ac3197c6bf97bcd81d4679cd51b25b))
- Update zdr.md by [@ssaantunes](https://github.com/ssaantunes) ([`fdc67da`](https://github.com/mozilla-ai/otari/commit/fdc67daac70213b5cf7948b16ec868b6b09bdb4b))


### Performance

- **usage:** Read the usage summary from the hourly rollup by [@daavoo](https://github.com/daavoo) ([`7137b25`](https://github.com/mozilla-ai/otari/commit/7137b2582e61e070462c446e84ff202f6ff13cd9))
- **usage:** Build a summary's rollup cells once and leave the digest out of reads by [@daavoo](https://github.com/daavoo) ([`b48d389`](https://github.com/mozilla-ai/otari/commit/b48d389e3a20f67fababebed406be973d6e8704c))
- **vector-stores:** Resume interrupted files in [#4259](https://github.com/mozilla-ai/otari/pull/4259) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`9c049ee`](https://github.com/mozilla-ai/otari/commit/9c049ee136134dd02a0884ae6fb1968d95153cad))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.81.0...v0.82.0
## [0.81.0](https://github.com/mozilla-ai/otari/releases/tag/v0.81.0) - 2026-12-21



### Bug Fixes

- **web:** Ignore aborted chunk loads while the page is unloading in [#4244](https://github.com/mozilla-ai/otari/pull/4244) by [@otari-bot[bot]](https://github.com/otari-bot[bot]) ([`d0bd659`](https://github.com/mozilla-ai/otari/commit/d0bd6590c6dc498c19bb3462ce5993bc70ac0f16))
- Preserve tool images in the Responses to Chat Completions bridge in [#4252](https://github.com/mozilla-ai/otari/pull/4252) by [@tbille](https://github.com/tbille) ([`b90791c`](https://github.com/mozilla-ai/otari/commit/b90791c7d7e8c18d3157bf28f6e213623ccdb82a))


### Features

- **BREAKING:** **organizations:** Remove the old invitation flow from the server in [#4228](https://github.com/mozilla-ai/otari/pull/4228) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`1c9ca14`](https://github.com/mozilla-ai/otari/commit/1c9ca1483c97a96682a2a950bead75d3a56de6a0))
- **tools:** File search citations and follow-ups in [#4245](https://github.com/mozilla-ai/otari/pull/4245) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`e5e6277`](https://github.com/mozilla-ai/otari/commit/e5e6277ab36b1903832cc28cb90630dd80f6a43b))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.80.0...v0.81.0
## [0.80.0](https://github.com/mozilla-ai/otari/releases/tag/v0.80.0) - 2026-12-19



### Bug Fixes

- **tools:** Record a direct search or fetch on an organization key under the key's provider in [#4222](https://github.com/mozilla-ai/otari/pull/4222) by [@aittalam](https://github.com/aittalam) ([`3f7e20d`](https://github.com/mozilla-ai/otari/commit/3f7e20d1a938af02aa49e9184c90d5048b7b0789))
- **gateway:** Retry when LiteLLM rejects reasoning effort for Together AI in [#4229](https://github.com/mozilla-ai/otari/pull/4229) by [@tbille](https://github.com/tbille) ([`01a9a12`](https://github.com/mozilla-ai/otari/commit/01a9a124ea6cb05e5f41a617a7ea6621427b1fa0))
- **usage:** Keep redacted provider error details on rejected requests in [#4236](https://github.com/mozilla-ai/otari/pull/4236) by [@tbille](https://github.com/tbille) ([`16f8109`](https://github.com/mozilla-ai/otari/commit/16f81091322cf41be9ced7f7f7b767b2771267fa))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.79.0...v0.80.0
## [0.79.0](https://github.com/mozilla-ai/otari/releases/tag/v0.79.0) - 2026-12-18



### Bug Fixes

- **dashboard:** Warn before a demotion stops API keys in [#4115](https://github.com/mozilla-ai/otari/pull/4115) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`93de548`](https://github.com/mozilla-ai/otari/commit/93de5486ae25d499d8185893713cbf3088d64eb9))
- **web:** Link each session's date to its trace on one line by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`c5a2c88`](https://github.com/mozilla-ai/otari/commit/c5a2c88714f66c95be76dd4f7db84591e2ef0cd6))
- **web:** Say when a task is over budget and keep its figures on the row line by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`40da4ef`](https://github.com/mozilla-ai/otari/commit/40da4ef54cb55e11c96f2515fd73c81c631da946))
- **web:** Line up the columns of a task's model and session tables by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4d15328`](https://github.com/mozilla-ai/otari/commit/4d15328e1931305533f3778eb783a686493901f0))
- **catalog:** Show every hosted provider even when no models are visible in [#4226](https://github.com/mozilla-ai/otari/pull/4226) by [@tbille](https://github.com/tbille) ([`d316d30`](https://github.com/mozilla-ai/otari/commit/d316d30aa7d32705e50a2711d4898a81a8b3d804))


### Features

- **cli:** Map more model families to a provider on import in [#4220](https://github.com/mozilla-ai/otari/pull/4220) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`14da97c`](https://github.com/mozilla-ai/otari/commit/14da97cd6ca14a0aef119b20a645fbcf6029ee86))
- **vector-stores:** Search a vector store in [#4219](https://github.com/mozilla-ai/otari/pull/4219) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`abb747f`](https://github.com/mozilla-ai/otari/commit/abb747fc6a26a96bcea1bb0162566088e8f33994))
- **organizations:** Let workspace managers read invitations in [#4223](https://github.com/mozilla-ai/otari/pull/4223) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`40ab38c`](https://github.com/mozilla-ai/otari/commit/40ab38c3ce7eec2748ba35f76c72444a65611cac))
- **web:** Edit a task budget in a dialog from the row menu by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`33f1447`](https://github.com/mozilla-ai/otari/commit/33f14471bbfde4ed6255e17ad1c81e223e5fb66c))
- **web:** Link a task's model names to the model catalog in [#4221](https://github.com/mozilla-ai/otari/pull/4221) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`9a612a4`](https://github.com/mozilla-ai/otari/commit/9a612a40a8962242a43aa2ac943ef5be27a0081e))
- **vector-stores:** Add file search to the Responses API in [#4225](https://github.com/mozilla-ai/otari/pull/4225) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`d559f91`](https://github.com/mozilla-ai/otari/commit/d559f9138a6f90dd6b0efc0490a5bf0b29d0e0d2))
- **dashboard:** List invitations on People in [#4224](https://github.com/mozilla-ai/otari/pull/4224) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`33139fa`](https://github.com/mozilla-ai/otari/commit/33139fa90d81a99459f055517b90cceaa5fa1d9e))


### Performance

- **usage:** Keep an hourly rollup of the usage log in [#4102](https://github.com/mozilla-ai/otari/pull/4102) by [@daavoo](https://github.com/daavoo) ([`7274182`](https://github.com/mozilla-ai/otari/commit/72741828496f046ab64d08fdceab8f492a1d4b22))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.78.0...v0.79.0
## [0.78.0](https://github.com/mozilla-ai/otari/releases/tag/v0.78.0) - 2026-12-18



### Bug Fixes

- **setup:** Flag Hermes providers that cannot filter the model picker in [#4139](https://github.com/mozilla-ai/otari/pull/4139) by [@jigjigjig](https://github.com/jigjigjig) ([`103d08a`](https://github.com/mozilla-ai/otari/commit/103d08aa8ea3a595761c06658e97a37ff0221ddc))
- **setup:** Update unpinned Pi extensions for model picker filtering in [#4138](https://github.com/mozilla-ai/otari/pull/4138) by [@jigjigjig](https://github.com/jigjigjig) ([`2415915`](https://github.com/mozilla-ai/otari/commit/24159152f54975773afda169b3625812a9104486))
- **opencode:** Flag plugins that overlap Otari model discovery in [#4140](https://github.com/mozilla-ai/otari/pull/4140) by [@jigjigjig](https://github.com/jigjigjig) ([`be7c095`](https://github.com/mozilla-ai/otari/commit/be7c0951e9ad5b93b300fdfb4084c3fe41e6af00))
- **gateway:** Country-gate renamed decision providers, unblock provider-named aliases, honor choice env overrides in [#4144](https://github.com/mozilla-ai/otari/pull/4144) by [@jigjigjig](https://github.com/jigjigjig) ([`2205427`](https://github.com/mozilla-ai/otari/commit/22054279196e8f465a6ef3a2b20f270fcd8d84e8))
- **gateway:** Keep streamed checks and replay aligned with a finished answer in [#4150](https://github.com/mozilla-ai/otari/pull/4150) by [@jigjigjig](https://github.com/jigjigjig) ([`c5b4493`](https://github.com/mozilla-ai/otari/commit/c5b449381d4b6d5d1b44954d1061945783593466))
- **billing:** Settle side calls, refusals and interrupted requests where they ran and at what they cost in [#4156](https://github.com/mozilla-ai/otari/pull/4156) by [@jigjigjig](https://github.com/jigjigjig) ([`42c97c9`](https://github.com/mozilla-ai/otari/commit/42c97c9d8eac31e5c1a013ee8511131fc310b0be))
- **gateway:** Clean up refused claims and cancelled uploads in [#4146](https://github.com/mozilla-ai/otari/pull/4146) by [@jigjigjig](https://github.com/jigjigjig) ([`d77fb2a`](https://github.com/mozilla-ai/otari/commit/d77fb2a80101a1da0c6baa4e63185ab6b77f3395))
- **budgets:** Give back a hold whose usage row, ledger grow or ledger commit fails in [#4143](https://github.com/mozilla-ai/otari/pull/4143) by [@jigjigjig](https://github.com/jigjigjig) ([`5e6909a`](https://github.com/mozilla-ai/otari/commit/5e6909acae92789c09c4ddd14b842d0f86879bad))
- **cli:** Tell the agent its task budget on the first prompt in [#4155](https://github.com/mozilla-ai/otari/pull/4155) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`1096662`](https://github.com/mozilla-ai/otari/commit/1096662369ff19a9f2eae6f92749fcd42ffe2dbf))
- **auth:** Drop access that a role change, block, or replay should end in [#4147](https://github.com/mozilla-ai/otari/pull/4147) by [@jigjigjig](https://github.com/jigjigjig) ([`1f4237f`](https://github.com/mozilla-ai/otari/commit/1f4237ffe62a7a5fa5b2df4b038f94f2aed040d4))
- **budgets:** Hold spend caps from file upload through spend in [#4152](https://github.com/mozilla-ai/otari/pull/4152) by [@jigjigjig](https://github.com/jigjigjig) ([`aeb318b`](https://github.com/mozilla-ai/otari/commit/aeb318b5faf8c52f45932dd8662c23ede98942be))
- **pricing:** Show and route the rate that is already in force in [#4148](https://github.com/mozilla-ai/otari/pull/4148) by [@jigjigjig](https://github.com/jigjigjig) ([`94f4985`](https://github.com/mozilla-ai/otari/commit/94f4985fe4055a36bb21225bfbce48132afbaa21))
- **organizations:** Carry an invitee's address and return path into sign-up in [#4119](https://github.com/mozilla-ai/otari/pull/4119) by [@peteski22](https://github.com/peteski22) ([`b8e51db`](https://github.com/mozilla-ai/otari/commit/b8e51db549ebef28164b3c7a3bd77d0868d6eb67))
- **cli:** Pause the agent before a step passes its task budget in [#4158](https://github.com/mozilla-ai/otari/pull/4158) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`d7643ac`](https://github.com/mozilla-ai/otari/commit/d7643acfe84ac3e835a6548ae293e346424a7ef4))
- **gateway:** Keep pasted secrets out of view and honor address rules in [#4149](https://github.com/mozilla-ai/otari/pull/4149) by [@jigjigjig](https://github.com/jigjigjig) ([`11c764b`](https://github.com/mozilla-ai/otari/commit/11c764b438e59a8762528f567228825e493dddfa))
- **web:** Open API keys from /settings/api-keys, where oh-my-pi's login links by [@jigjigjig](https://github.com/jigjigjig) ([`61d21ab`](https://github.com/mozilla-ai/otari/commit/61d21abb501d56c32ac6b31b076c9779eaea3c0d))
- **web:** Open /settings/api-keys to every role and keep its query in [#4172](https://github.com/mozilla-ai/otari/pull/4172) by [@jigjigjig](https://github.com/jigjigjig) ([`ef1f4be`](https://github.com/mozilla-ai/otari/commit/ef1f4be321b895379e7dd650855c784caa4f67c4))
- **web:** Hide user columns and filters in a workspace with one member in [#4177](https://github.com/mozilla-ai/otari/pull/4177) by [@jigjigjig](https://github.com/jigjigjig) ([`c506bf9`](https://github.com/mozilla-ai/otari/commit/c506bf9e9e72bc7b95b33c4135561460271a6c9c))
- **langchain:** Send HTTPX's default User-Agent on media requests and bump to 0.3.0 in [#4199](https://github.com/mozilla-ai/otari/pull/4199) by [@tbille](https://github.com/tbille) ([`15d1703`](https://github.com/mozilla-ai/otari/commit/15d1703f7c09e4709af61f266ac5a781f1ab5de9))
- **codex:** Bridge namespaced functions and route search per provider in [#4201](https://github.com/mozilla-ai/otari/pull/4201) by [@tbille](https://github.com/tbille) ([`db9d0eb`](https://github.com/mozilla-ai/otari/commit/db9d0eb026b35a6abe9fade53e3942aa66c97571))


### Features

- **cli:** Tell the agent the budget of its branch by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`047e0de`](https://github.com/mozilla-ai/otari/commit/047e0dedfbe9aeebc47c1f7af25777d49ba31cfc))
- **cli:** Add otari task to read and set a branch's budget by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`edd42f7`](https://github.com/mozilla-ai/otari/commit/edd42f7daa385d6940e2df301ebca3a8c09070e5))
- **traces:** Show logos for DeepSeek Harness, gptel and SDK aliases, and keep the Otari logo for Otari's clients in [#4142](https://github.com/mozilla-ai/otari/pull/4142) by [@tbille](https://github.com/tbille) ([`b83a3d4`](https://github.com/mozilla-ai/otari/commit/b83a3d4e49b3f251cffa182b4043073df3aa2341))
- **dashboard:** Show and set a task's budget on the tasks tab in [#4042](https://github.com/mozilla-ai/otari/pull/4042) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`539dad2`](https://github.com/mozilla-ai/otari/commit/539dad258abb527915db701118903589c6fac7af))
- **organizations:** Say why an invitation resend is unavailable by [@peteski22](https://github.com/peteski22) ([`4745793`](https://github.com/mozilla-ai/otari/commit/47457931b3bd175e4a20126947cb82115255d295))
- **organizations:** List invitations and decline one over the new flow by [@peteski22](https://github.com/peteski22) ([`b6e8e93`](https://github.com/mozilla-ai/otari/commit/b6e8e9304e0f264a19fc301df0c66707d5043650))
- **BREAKING:** **organizations:** Switch invitations to the new flow by [@peteski22](https://github.com/peteski22) ([`1f3d916`](https://github.com/mozilla-ai/otari/commit/1f3d916160d98bdba4c280d7423ade2c7ae7ca55))
- **BREAKING:** **organizations:** Clear what the old invitation flow left by [@peteski22](https://github.com/peteski22) ([`7498afc`](https://github.com/mozilla-ai/otari/commit/7498afc0d3c83339609eb3ebb026cfa4f4832064))
- **BREAKING:** **organizations:** Drop the invitation mail limit per organization by [@peteski22](https://github.com/peteski22) ([`24debe8`](https://github.com/mozilla-ai/otari/commit/24debe8c318c6ff6d92813a74e98c459cf8a8379))
- **organizations:** List the addresses waiting on an invitation by [@peteski22](https://github.com/peteski22) ([`e4a2944`](https://github.com/mozilla-ai/otari/commit/e4a294402b2e23008ec84d0e8987e83b4f74504a))
- **BREAKING:** **organizations:** Rename the cross-organization invitation limit by [@peteski22](https://github.com/peteski22) ([`7cde832`](https://github.com/mozilla-ai/otari/commit/7cde83292e08b95c9b43a783ff2444e6f4dfcd3e))
- **langchain:** Add an Otari sandbox backend for Deep Agents in [#4157](https://github.com/mozilla-ai/otari/pull/4157) by [@tbille](https://github.com/tbille) ([`6ea4e83`](https://github.com/mozilla-ai/otari/commit/6ea4e83a553dbec1577760906cd71f3bad3f4f39))
- **langchain:** Retrieve web documents and summarize chat usage in [#4160](https://github.com/mozilla-ai/otari/pull/4160) by [@tbille](https://github.com/tbille) ([`85ccc13`](https://github.com/mozilla-ai/otari/commit/85ccc1367d9cbf2ec6ae5ebe20f505f043fdb755))
- **langchain:** Add image and speech tools and a transcription loader in [#4163](https://github.com/mozilla-ai/otari/pull/4163) by [@tbille](https://github.com/tbille) ([`59c5ee3`](https://github.com/mozilla-ai/otari/commit/59c5ee3f9bf6a3ee6af42c991e23530d501e1295))
- **langchain:** Add agent attribution, routing and moderation middleware in [#4161](https://github.com/mozilla-ai/otari/pull/4161) by [@tbille](https://github.com/tbille) ([`fc56f73`](https://github.com/mozilla-ai/otari/commit/fc56f73379c7756db546c499f9aadbafa0cd8574))
- **BREAKING:** **langchain:** Add MCP tools and require trusted HTTP gateways in [#4162](https://github.com/mozilla-ai/otari/pull/4162) by [@tbille](https://github.com/tbille) ([`715d158`](https://github.com/mozilla-ai/otari/commit/715d158d1dc0bdc168811b84a5574c9071ccb209))
- **web:** Remember the trace view's Tree or Timeline choice in [#4175](https://github.com/mozilla-ai/otari/pull/4175) by [@jigjigjig](https://github.com/jigjigjig) ([`075453e`](https://github.com/mozilla-ai/otari/commit/075453e3b3adfd144498aca75ca8987855798edb))
- **web:** Remember the last time range on Activity, Requests and Sessions in [#4174](https://github.com/mozilla-ai/otari/pull/4174) by [@jigjigjig](https://github.com/jigjigjig) ([`f3c85e4`](https://github.com/mozilla-ai/otari/commit/f3c85e4f79813b03626d54a338121c62fe2de7b7))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.77.0...v0.78.0
## [0.77.0](https://github.com/mozilla-ai/otari/releases/tag/v0.77.0) - 2026-12-17



### Bug Fixes

- **organization:** Keep a workspace's default budget when Edit member adds someone to it in [#4047](https://github.com/mozilla-ai/otari/pull/4047) by [@jigjigjig](https://github.com/jigjigjig) ([`f5767b5`](https://github.com/mozilla-ai/otari/commit/f5767b5f78af1262076f899a60e8163fe2d1becf))
- **extractors:** Refuse XML entity declarations in Office files in [#4061](https://github.com/mozilla-ai/otari/pull/4061) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`9ab95d7`](https://github.com/mozilla-ai/otari/commit/9ab95d75fe6fcd5fb40f9f8a1361c1bf55cdea8a))
- **migrations:** Chain the Playground harness migration after vector store ingestion in [#4080](https://github.com/mozilla-ai/otari/pull/4080) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`cd5b0fc`](https://github.com/mozilla-ai/otari/commit/cd5b0fcbd4365b6189d70fa7a50d608f9f53a620))
- **extractors:** Bound what Office file markup can cost in [#4077](https://github.com/mozilla-ai/otari/pull/4077) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`67c1fae`](https://github.com/mozilla-ai/otari/commit/67c1faeb0053bef300b8c2093d54e2c647b18c39))
- **ci:** Open the automation pull request from a job that never runs the agent by [@daavoo](https://github.com/daavoo) ([`84fdcc3`](https://github.com/mozilla-ai/otari/commit/84fdcc39092f0f248a904d9c73318de1fec25762))
- **billing:** Bill provider-run code execution in [#4098](https://github.com/mozilla-ai/otari/pull/4098) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`4379d1c`](https://github.com/mozilla-ai/otari/commit/4379d1c941585777e54bb641fc7dac08d69ef3f5))
- **gateway:** Report unavailable models on pass-through requests in [#4105](https://github.com/mozilla-ai/otari/pull/4105) by [@jigjigjig](https://github.com/jigjigjig) ([`f9b48be`](https://github.com/mozilla-ai/otari/commit/f9b48bec07e4ad4127a9c602ffff1beae63df1dd))
- **usage:** Restrict members and viewers to their own requests in [#4114](https://github.com/mozilla-ai/otari/pull/4114) by [@jigjigjig](https://github.com/jigjigjig) ([`ef8676c`](https://github.com/mozilla-ai/otari/commit/ef8676ccc8cf90b47e3ccec28564edd94ab1dd56))
- **gateway:** Refuse stored response state on a managed credential before funding in [#4121](https://github.com/mozilla-ai/otari/pull/4121) by [@jigjigjig](https://github.com/jigjigjig) ([`bdb6d00`](https://github.com/mozilla-ai/otari/commit/bdb6d003451cf9e0e76654195e0249e920778f12))
- **gateway:** Give OpenAI-compatible routes an OpenAI-shaped error body in [#4120](https://github.com/mozilla-ai/otari/pull/4120) by [@jigjigjig](https://github.com/jigjigjig) ([`fdd147b`](https://github.com/mozilla-ai/otari/commit/fdd147b0c3c8610e03254c7fbfd814dff96b051a))
- **organizations:** Hash an invitation password above the lock by [@peteski22](https://github.com/peteski22) ([`3d476f1`](https://github.com/mozilla-ai/otari/commit/3d476f11ba58c42ba935aa69f4cabed300ac820c))
- **core:** Track a held lock per connection, not per task by [@peteski22](https://github.com/peteski22) ([`555d68b`](https://github.com/mozilla-ai/otari/commit/555d68bab849dfcd6dabf56f8530d9f1b8aaa74c))
- **core:** Keep the held-lock mark when a session closes itself by [@peteski22](https://github.com/peteski22) ([`2a6fb97`](https://github.com/mozilla-ai/otari/commit/2a6fb972d264bf0104ec72f093f2af81ea8b2284))
- **organizations:** Decide an accept from the committed SSO switch by [@peteski22](https://github.com/peteski22) ([`f8d8dfe`](https://github.com/mozilla-ai/otari/commit/f8d8dfe1357928a2042eb5e81c7d404508940872))
- **core:** Ask the statement whether it takes a lock by [@peteski22](https://github.com/peteski22) ([`f9dd6de`](https://github.com/mozilla-ai/otari/commit/f9dd6dedf9b04d29921c47be019cbdfd3fb7ac8a))
- **identity:** Release the eligibility read before equalizing timing by [@peteski22](https://github.com/peteski22) ([`1f3be39`](https://github.com/mozilla-ai/otari/commit/1f3be393a6c208209d1ebfb67d01ab3f4fc777c2))
- **core:** Report a derivation under a lock in a deployment by [@peteski22](https://github.com/peteski22) ([`c0a3e10`](https://github.com/mozilla-ai/otari/commit/c0a3e1032bf3cbea957b6d5749a552df55adc43c))
- **core:** Keep a lock a child task inherited from its parent in [#4086](https://github.com/mozilla-ai/otari/pull/4086) by [@peteski22](https://github.com/peteski22) ([`8a0e7f9`](https://github.com/mozilla-ai/otari/commit/8a0e7f9dfcf2668ba85cb8e4754e5506ee6291d2))
- **dashboard:** Load MCP logos and capture traces when the API is on another origin in [#4113](https://github.com/mozilla-ai/otari/pull/4113) by [@macaab26](https://github.com/macaab26) ([`7f7cc2d`](https://github.com/mozilla-ai/otari/commit/7f7cc2d57c0cff33e0b580a4b8c41e8fd1a3f950))
- **release:** Match only Otari version tags in [#4137](https://github.com/mozilla-ai/otari/pull/4137) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`604e80f`](https://github.com/mozilla-ai/otari/commit/604e80f7f50b7186ac6915f57eba8e258ef306ba))


### Features

- **BREAKING:** **people:** Merge the workspace roster into People in [#4044](https://github.com/mozilla-ai/otari/pull/4044) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`dd317d6`](https://github.com/mozilla-ai/otari/commit/dd317d6bbce5811af2843ddfdea6932b7f7e24a4))
- **organization:** Say which role is the organization's, and confirm before granting admin or owner in [#4050](https://github.com/mozilla-ai/otari/pull/4050) by [@jigjigjig](https://github.com/jigjigjig) ([`6f2a51d`](https://github.com/mozilla-ai/otari/commit/6f2a51d0be881538c5d40736ffc4dddd162e5013))
- **vector-stores:** Ingest attached files in [#4045](https://github.com/mozilla-ai/otari/pull/4045) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`2fdac80`](https://github.com/mozilla-ai/otari/commit/2fdac805012ba165f956b2e341b1f46a4194d7e9))
- **traces:** Show SDK, runtime and browser logos, and name the Playground in [#4072](https://github.com/mozilla-ai/otari/pull/4072) by [@tbille](https://github.com/tbille) ([`a2ea2a9`](https://github.com/mozilla-ai/otari/commit/a2ea2a96feecc156c9033366c8ae9babf782868e))
- **traces:** Record Anthropic's provider-run web fetches in [#4076](https://github.com/mozilla-ai/otari/pull/4076) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`6bf719d`](https://github.com/mozilla-ai/otari/commit/6bf719d298df45454c1b1cccc670d0cbf9965264))
- **settings:** Add ip_consent_providers by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`d0d2b9e`](https://github.com/mozilla-ai/otari/commit/d0d2b9ed33ba67f84c7c60430b1fc4b5fbb8fff3))
- **auth:** Store the IP and country only with the person's consent by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`b0b3a0d`](https://github.com/mozilla-ai/otari/commit/b0b3a0d7897e9463a2ce619011130600cd3e7a75))
- **auth:** Give or withdraw IP consent from the profile by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`5867f22`](https://github.com/mozilla-ai/otari/commit/5867f226141c803238157d6fd53adb57ed07ef6e))
- **dashboard:** Add the IP consent checkbox and account card by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`af31a6a`](https://github.com/mozilla-ai/otari/commit/af31a6a1c3291a0bb7555aea092a9bce3a13ea6e))
- **gateway:** Close ip_consent_providers to a person without consent by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2904882`](https://github.com/mozilla-ai/otari/commit/290488215ff2163d7c6434780babdc957c9e549e))
- **logs:** Leave the caller's IP address out of the logs in [#4073](https://github.com/mozilla-ai/otari/pull/4073) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`bbdd8ef`](https://github.com/mozilla-ai/otari/commit/bbdd8ef4dad6e8127fac7b54c5cafb742795c2fc))
- **langchain:** Add embeddings and fix chat serialization in [#4082](https://github.com/mozilla-ai/otari/pull/4082) by [@tbille](https://github.com/tbille) ([`b57e610`](https://github.com/mozilla-ai/otari/commit/b57e61051d811bc163f9060f66f3be5de8d5cbed))
- **traces:** Record provider-run code execution in [#4083](https://github.com/mozilla-ai/otari/pull/4083) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`c09d5aa`](https://github.com/mozilla-ai/otari/commit/c09d5aa2a984774b85ce051f37c9a855acb1aef0))
- **responses:** Forward Anthropic code execution tools in [#4087](https://github.com/mozilla-ai/otari/pull/4087) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`1f90f5b`](https://github.com/mozilla-ai/otari/commit/1f90f5b1a12dc7d659b98276dfef3a4bac317d5f))
- **langchain:** Rerank retrieved documents through Otari in [#4089](https://github.com/mozilla-ai/otari/pull/4089) by [@tbille](https://github.com/tbille) ([`b059568`](https://github.com/mozilla-ai/otari/commit/b059568141098e51cf36bc5c2e8f0a0187e33c3c))
- **langchain:** Add Otari model discovery, profiles and routing in [#4090](https://github.com/mozilla-ai/otari/pull/4090) by [@tbille](https://github.com/tbille) ([`d181870`](https://github.com/mozilla-ai/otari/commit/d181870b8e799a446a8ee9b6e9f09d6cb50a2e19))
- **langchain:** Add direct web search and fetch tools in [#4091](https://github.com/mozilla-ai/otari/pull/4091) by [@tbille](https://github.com/tbille) ([`724e539`](https://github.com/mozilla-ai/otari/commit/724e53967159397d12480bf9d46256e5c82f6511))
- **langchain:** Track ChatOtari sessions, routing and spend in [#4092](https://github.com/mozilla-ai/otari/pull/4092) by [@tbille](https://github.com/tbille) ([`756f19f`](https://github.com/mozilla-ai/otari/commit/756f19f0d8baad341e9e7b76539bd39448ca9e36))
- **traces:** Count sessions per user by [@daavoo](https://github.com/daavoo) ([`09db42f`](https://github.com/mozilla-ai/otari/commit/09db42fcaff1d896efb3bfd66edf87bc1b2d710a))
- **BREAKING:** **vector-stores:** Make stores private by default in [#4094](https://github.com/mozilla-ai/otari/pull/4094) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`7d4c172`](https://github.com/mozilla-ai/otari/commit/7d4c1721c4290ab9e25e430651315c5eccccd3a5))
- **dashboard:** Put owners and admins in every workspace in [#4078](https://github.com/mozilla-ai/otari/pull/4078) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`2b9083e`](https://github.com/mozilla-ai/otari/commit/2b9083ec98c596d7ee84ec4341152926cacf6806))
- **playground:** Show each reply's cost in the stats readout in [#4099](https://github.com/mozilla-ai/otari/pull/4099) by [@jigjigjig](https://github.com/jigjigjig) ([`f3b6c2d`](https://github.com/mozilla-ai/otari/commit/f3b6c2d4ce40f3954f92857c4d5c78feca195f70))
- **dashboard:** Show a not-found page for unknown addresses in [#4116](https://github.com/mozilla-ai/otari/pull/4116) by [@jigjigjig](https://github.com/jigjigjig) ([`94e4cf6`](https://github.com/mozilla-ai/otari/commit/94e4cf65aef0c783c72404f9cff34e81f8214924))
- **setup:** Refresh coding models when launching Otari tools in [#4117](https://github.com/mozilla-ai/otari/pull/4117) by [@jigjigjig](https://github.com/jigjigjig) ([`6201e57`](https://github.com/mozilla-ai/otari/commit/6201e57e3f78929f87cd038ba86530b38929e228))
- **core:** Refuse a key derivation while a transaction holds a lock by [@peteski22](https://github.com/peteski22) ([`0529e1e`](https://github.com/mozilla-ai/otari/commit/0529e1e1260c10e4cca260473ba9de774461cece))
- **usage:** Store the budget a user sets for a branch by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2314f53`](https://github.com/mozilla-ai/otari/commit/2314f53070bd2e0d1d2a38c22b3bcc9fa35a1f84))
- **usage:** Let a user budget a branch and read the budget back in [#4040](https://github.com/mozilla-ai/otari/pull/4040) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`ecccbc1`](https://github.com/mozilla-ai/otari/commit/ecccbc12f070054c274ff14e4454aae2bc82919a))


### Performance

- **people:** Count sessions on the server and read only a person's own rows by [@daavoo](https://github.com/daavoo) ([`18f8f6e`](https://github.com/mozilla-ai/otari/commit/18f8f6ed967fc72f9c87774609199feec2bb9684))
- **dashboard:** Read filter options when a picker opens by [@daavoo](https://github.com/daavoo) ([`4c520f1`](https://github.com/mozilla-ai/otari/commit/4c520f123cb9ba4294be373320efd301ab3b5bb1))
- **dashboard:** Read at most five own requests for the star prompt in [#4056](https://github.com/mozilla-ai/otari/pull/4056) by [@daavoo](https://github.com/daavoo) ([`0b4f71b`](https://github.com/mozilla-ai/otari/commit/0b4f71b4158ade809488d8514de1444ee9d671a7))
- **usage:** Skip unused time series and lighten Home cost comparisons in [#4118](https://github.com/mozilla-ai/otari/pull/4118) by [@tbille](https://github.com/tbille) ([`1ecce3d`](https://github.com/mozilla-ai/otari/commit/1ecce3d7cbe4be55c026d6e1730c118b408d7f31))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.76.0...v0.77.0
## [0.76.0](https://github.com/mozilla-ai/otari/releases/tag/v0.76.0) - 2026-12-15



### Bug Fixes

- **mcp:** Leave a call to the request's own tool with its client by [@daavoo](https://github.com/daavoo) ([`be95610`](https://github.com/mozilla-ai/otari/commit/be95610977a29569d31fb1cb55ecf02153f54826))
- Keep refusing a granted server tool named like a declared built-in by [@daavoo](https://github.com/daavoo) ([`afbc612`](https://github.com/mozilla-ai/otari/commit/afbc612421d70ef4a78ff4a9ddec3d1fd21b5dd6))
- Refuse a granted server tool named like a built-in the client also declares in [#4013](https://github.com/mozilla-ai/otari/pull/4013) by [@daavoo](https://github.com/daavoo) ([`3a02146`](https://github.com/mozilla-ai/otari/commit/3a021466d54e9ec618c8832b70c276a34c2cc1f1))
- **mcp:** Offer the tools of every tools/list page from a server in [#3834](https://github.com/mozilla-ai/otari/pull/3834) by [@pcbeingused33](https://github.com/pcbeingused33) ([`b6b361d`](https://github.com/mozilla-ai/otari/commit/b6b361dd5e6ea398981dd3fb8d5c140c0063578a))
- **cli:** Let setup's test request succeed on the free first request in [#4048](https://github.com/mozilla-ai/otari/pull/4048) by [@jigjigjig](https://github.com/jigjigjig) ([`53cc274`](https://github.com/mozilla-ai/otari/commit/53cc274ef63107ad176336b524e966a5a6f1c2b5))


### Features

- **web:** Add a Toast to the design system and raise it for Undo and results out of view in [#4054](https://github.com/mozilla-ai/otari/pull/4054) by [@jigjigjig](https://github.com/jigjigjig) ([`010fe5c`](https://github.com/mozilla-ai/otari/commit/010fe5c93b48fa266eed0ee0ba9e622c2b3447e4))
- **billing:** Tell a billing port when a request carries a tool's result in [#4053](https://github.com/mozilla-ai/otari/pull/4053) by [@jigjigjig](https://github.com/jigjigjig) ([`e7e9b56`](https://github.com/mozilla-ai/otari/commit/e7e9b56cf5d3e14bc18a80b0a70da9729d913be5))


### Performance

- **usage:** Index workspace request pages and tool filters in [#4057](https://github.com/mozilla-ai/otari/pull/4057) by [@jigjigjig](https://github.com/jigjigjig) ([`6d14a18`](https://github.com/mozilla-ai/otari/commit/6d14a18d5a6861bad0f0e1558a4c5f50891348db))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.75.1...v0.76.0
## [0.75.1](https://github.com/mozilla-ai/otari/releases/tag/v0.75.1) - 2026-12-15



### Bug Fixes

- **routes:** Log the sandbox failure class, not the raw exception by [@daavoo](https://github.com/daavoo) ([`b5e4d60`](https://github.com/mozilla-ai/otari/commit/b5e4d60d8017b17d1d429e946d6e0a22b3224670))
- **identity:** Hash a reset password before taking the identity's row lock in [#4028](https://github.com/mozilla-ai/otari/pull/4028) by [@peteski22](https://github.com/peteski22) ([`4d16670`](https://github.com/mozilla-ai/otari/commit/4d16670409bed2c8e47accafacdcc71e966c55ea))
- **budgets:** Read on a reasoning model's stream after the client leaves by [@daavoo](https://github.com/daavoo) ([`5a80e57`](https://github.com/mozilla-ai/otari/commit/5a80e57bdc6135f1ffcab83cc6cf0cae972ecd29))
- Leave the stream label out of the read-on warning by [@daavoo](https://github.com/daavoo) ([`de20d7a`](https://github.com/mozilla-ai/otari/commit/de20d7aab3035fa2aeb52ccb90d211e485d1b937))
- Settle an abandoned stream's hold on its stored context and its cache input once by [@daavoo](https://github.com/daavoo) ([`bbc4fe3`](https://github.com/mozilla-ai/otari/commit/bbc4fe3a7aff330d3c8657b27d3e73c0313a6b1a))
- **budgets:** Count cache input beside the prompt in an abandoned stream's settled total by [@daavoo](https://github.com/daavoo) ([`f5decb5`](https://github.com/mozilla-ai/otari/commit/f5decb53a5076c41c71e485cd531924a17f6a140))
- **budgets:** Keep a stated cost and file copying out of an abandoned stream's read on by [@daavoo](https://github.com/daavoo) ([`5261f3f`](https://github.com/mozilla-ai/otari/commit/5261f3ffea5d92c94e81933cc92264712430b02d))
- **budgets:** Charge an abandoned stream's hold beside its reported usage in [#4012](https://github.com/mozilla-ai/otari/pull/4012) by [@daavoo](https://github.com/daavoo) ([`b784207`](https://github.com/mozilla-ai/otari/commit/b784207d89659725d3e3a32855b060e9179515e7))
- **web:** Show the pointer on checkboxes and radio options in [#4046](https://github.com/mozilla-ai/otari/pull/4046) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`c404530`](https://github.com/mozilla-ai/otari/commit/c40453039b8ad3d60ebc23324e4c41ec910ce967))
- **sponsorship:** Serve functions the caller runs on sponsored terms and say why a refused request was not in [#4049](https://github.com/mozilla-ai/otari/pull/4049) by [@jigjigjig](https://github.com/jigjigjig) ([`abacede`](https://github.com/mozilla-ai/otari/commit/abacedebe2dd7e0aa2133520f8db02d1be7dcdb1))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.75.0...v0.75.1
## [0.75.0](https://github.com/mozilla-ai/otari/releases/tag/v0.75.0) - 2026-12-15



### Bug Fixes

- **cli:** Require exact semver pin in pi_user_extension and drop unused shlex in [#4007](https://github.com/mozilla-ai/otari/pull/4007) by [@daavoo](https://github.com/daavoo) ([`ff824ac`](https://github.com/mozilla-ai/otari/commit/ff824acc5c250d874f04d9d9d160c3d204e1bea7))
- **traces:** Show the Otari logo for SDK clients in [#4024](https://github.com/mozilla-ai/otari/pull/4024) by [@tbille](https://github.com/tbille) ([`b293c0e`](https://github.com/mozilla-ai/otari/commit/b293c0e1742449dd15019fd03f9103a061912597))
- Forward native Anthropic search through Responses in [#4023](https://github.com/mozilla-ai/otari/pull/4023) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`5984c34`](https://github.com/mozilla-ai/otari/commit/5984c344d026e47f1aaebf59fd1968c3df043f92))
- **routing:** Place a provider-reported stream error instead of logging it as unknown in [#4025](https://github.com/mozilla-ai/otari/pull/4025) by [@tbille](https://github.com/tbille) ([`a856773`](https://github.com/mozilla-ai/otari/commit/a856773f59a433b7d70e833e5f75d0908e7f796c))
- **traces:** Remove duplicate single-model tooltip in [#4038](https://github.com/mozilla-ai/otari/pull/4038) by [@tbille](https://github.com/tbille) ([`8506088`](https://github.com/mozilla-ai/otari/commit/85060889b9531f804e44ab94405acc40a5ce3c74))


### Features

- **traces:** Show search charge on trace search nodes in [#4017](https://github.com/mozilla-ai/otari/pull/4017) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`0edc9de`](https://github.com/mozilla-ai/otari/commit/0edc9de768aea3dc1a696c5c66de278fb487aa8c))
- **traces:** Record Anthropic native web searches on Chat and the Responses bridge in [#4015](https://github.com/mozilla-ai/otari/pull/4015) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`3c88076`](https://github.com/mozilla-ai/otari/commit/3c88076298775490be9309edd0b30bc40fcc8bb0))
- **vector-stores:** OpenAI-shaped vector store routes in [#4016](https://github.com/mozilla-ai/otari/pull/4016) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`606c3ca`](https://github.com/mozilla-ai/otari/commit/606c3ca4e545cf8ab03df1a1a93d428ca9adf089))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.74.0...v0.75.0
## [0.74.0](https://github.com/mozilla-ai/otari/releases/tag/v0.74.0) - 2026-12-14



### Bug Fixes

- **traces:** Show a workspace member only their own sessions in [#3971](https://github.com/mozilla-ai/otari/pull/3971) by [@tbille](https://github.com/tbille) ([`b3aaed4`](https://github.com/mozilla-ai/otari/commit/b3aaed4eef42ea9a1dcbf61dba931a2a73b75a68))
- **playground:** Refresh stale workspace tools on focus, send, and error in [#3842](https://github.com/mozilla-ai/otari/pull/3842) by [@Mohamed-El-Mouhib](https://github.com/Mohamed-El-Mouhib) ([`8ecce39`](https://github.com/mozilla-ai/otari/commit/8ecce398e8a58cc1078329d2a811313842fb6716))
- **sdk-codegen:** Keep the regenerated client core compiling in every SDK in [#3974](https://github.com/mozilla-ai/otari/pull/3974) by [@tbille](https://github.com/tbille) ([`042d657`](https://github.com/mozilla-ai/otari/commit/042d65718df41ede6c55b386325ef0c62e88e98e))
- **budgets:** Hold what the provider bills for a request in [#3994](https://github.com/mozilla-ai/otari/pull/3994) by [@daavoo](https://github.com/daavoo) ([`19ff6bc`](https://github.com/mozilla-ai/otari/commit/19ff6bc4a229b0213095c60b2e98874bb9c5da92))
- **deps:** Drop orjson, whose advisories no release clears by [@daavoo](https://github.com/daavoo) ([`1877d4d`](https://github.com/mozilla-ai/otari/commit/1877d4d59235d4f4be9348c55f679fc2f4a14cf4))
- **budgets:** Charge the per-request rate for a stream the client left by [@daavoo](https://github.com/daavoo) ([`19544b7`](https://github.com/mozilla-ai/otari/commit/19544b7e3e374cafbcd191591cd223abb7e8e820))
- **streaming:** Settle an upstream failure as one when the client leaves during its error event in [#3996](https://github.com/mozilla-ai/otari/pull/3996) by [@daavoo](https://github.com/daavoo) ([`cd704e8`](https://github.com/mozilla-ai/otari/commit/cd704e84e3994f1f9e584e3567401ba30fa72f2d))
- Resolve high-risk bugs and anti-patterns across gateway, cli, and web by [@daavoo](https://github.com/daavoo) ([`764b3e3`](https://github.com/mozilla-ai/otari/commit/764b3e33e31263edbc7a8b3d02b4ef57e1e1cbcf))
- Update billing test doubles, lock classification, and review findings in [#4001](https://github.com/mozilla-ai/otari/pull/4001) by [@daavoo](https://github.com/daavoo) ([`bacdb3b`](https://github.com/mozilla-ai/otari/commit/bacdb3b6acb4647c6084aa0ce19c2f0e6e673eba))
- **budgets:** Keep a member's spend ceiling and spend when they are removed and added back by [@daavoo](https://github.com/daavoo) ([`ef13df8`](https://github.com/mozilla-ai/otari/commit/ef13df85d65ed05e33204924caf68ffb6e184552))
- **budgets:** Delete a member's ceilings when their account is deleted by [@daavoo](https://github.com/daavoo) ([`0008079`](https://github.com/mozilla-ai/otari/commit/0008079f7b51050387d310b73f1fc064e6552166))
- **cli:** Report the branch after a failed bash call too by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`6a2d800`](https://github.com/mozilla-ai/otari/commit/6a2d8007626a415f4bd1f3242d7c78d2144711e2))
- **cli:** Drop git config comments from the reported repository in [#4004](https://github.com/mozilla-ai/otari/pull/4004) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`299290e`](https://github.com/mozilla-ai/otari/commit/299290eaf444b63e04c8e85d7094dfe13c41b57a))
- **data:** Take SQLite's write lock on the identity and setup guide rows in [#3973](https://github.com/mozilla-ai/otari/pull/3973) by [@peteski22](https://github.com/peteski22) ([`308a34a`](https://github.com/mozilla-ai/otari/commit/308a34a3f802c6664bbbb77a573161a84a8e5b63))


### Features

- **BREAKING:** **organizations:** Say why a membership ended, and restore a removal by verb in [#3975](https://github.com/mozilla-ai/otari/pull/3975) by [@peteski22](https://github.com/peteski22) ([`ec1cd7f`](https://github.com/mozilla-ai/otari/commit/ec1cd7f71537501ff535153dd9a57359f715ec29))
- **traces:** Prepare provider-native search observations in [#3965](https://github.com/mozilla-ai/otari/pull/3965) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`8a76940`](https://github.com/mozilla-ai/otari/commit/8a76940850e7eae9249f97e2df02cbd8f7f7c3ad))
- **cli:** Report a session's repository and branch to otari in [#3989](https://github.com/mozilla-ai/otari/pull/3989) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`73b4899`](https://github.com/mozilla-ai/otari/commit/73b48997ce7497c69e16802bdebdd73e2a1641d6))
- **usage:** Keep the repository and branch a session reports in [#3990](https://github.com/mozilla-ai/otari/pull/3990) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4cfbf62`](https://github.com/mozilla-ai/otari/commit/4cfbf62aa4772471607fa9f0e0c613d244b49847))
- **traces:** Record provider-native web searches in [#3980](https://github.com/mozilla-ai/otari/pull/3980) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`6f95f99`](https://github.com/mozilla-ai/otari/commit/6f95f9944c95bad75709bcc72a5f086b1738f0d9))
- **usage:** Read what each branch cost by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`1a02620`](https://github.com/mozilla-ai/otari/commit/1a026207a745af8e14be15183e80d4dc0ffa1c71))
- **any-vector:** Add vector database library with Qdrant in [#3999](https://github.com/mozilla-ai/otari/pull/3999) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`52c9ba7`](https://github.com/mozilla-ai/otari/commit/52c9ba7c6ee89b1e14242484f948d3c18041bdba))
- **dashboard:** Show what each branch cost as a tasks tab by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`56a1e70`](https://github.com/mozilla-ai/otari/commit/56a1e70829a2be6ff6b57980d4df50bb0c134f6b))


### Other

- Update zdr.md by [@ssaantunes](https://github.com/ssaantunes) ([`2eb213f`](https://github.com/mozilla-ai/otari/commit/2eb213f11fbab9ef40e5823d5c714876abadd49c))


### Performance

- **providers:** Skip the OpenAI SDK's request transform where it cannot change the body in [#3998](https://github.com/mozilla-ai/otari/pull/3998) by [@jigjigjig](https://github.com/jigjigjig) ([`77a2b09`](https://github.com/mozilla-ai/otari/commit/77a2b09213080f9620d915f9f01c53f5a8520cca))



### New Contributors

- [@Mohamed-El-Mouhib](https://github.com/Mohamed-El-Mouhib) made their first contribution in [#3842](https://github.com/mozilla-ai/otari/pull/3842)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.73.0...v0.74.0
## [0.73.0](https://github.com/mozilla-ai/otari/releases/tag/v0.73.0) - 2026-12-11



### Bug Fixes

- **cli:** Skip sessions Otari already recorded in claude-code import in [#3945](https://github.com/mozilla-ai/otari/pull/3945) by [@tbille](https://github.com/tbille) ([`d993237`](https://github.com/mozilla-ai/otari/commit/d993237af92fb3ddbf9e9ebe2ca5b9842e8a7ddf))
- **guardrails:** Catch qualified .env paths in the starter shell gate in [#3947](https://github.com/mozilla-ai/otari/pull/3947) by [@tbille](https://github.com/tbille) ([`ce71b5c`](https://github.com/mozilla-ai/otari/commit/ce71b5cd0a30cfac15d63ccf673644ec7d0388b8))


### Features

- **web:** Ask people who use Otari to star it on GitHub in [#3953](https://github.com/mozilla-ai/otari/pull/3953) by [@jigjigjig](https://github.com/jigjigjig) ([`1a41c2a`](https://github.com/mozilla-ai/otari/commit/1a41c2a53a52237f92e0ac106593635618c99a79))
- **auth:** Record the ip and country a signup came from by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`da7a63c`](https://github.com/mozilla-ai/otari/commit/da7a63c729e4be4015253aca38bfc7d97861de2b))
- **auth:** Record where a provider sign-in that makes an account came from by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`b2bd6ac`](https://github.com/mozilla-ai/otari/commit/b2bd6accfd7289736c9c9ac91e98f2415629e82a))
- **auth:** Record the ip and country when an account first accepts the terms by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2ac2702`](https://github.com/mozilla-ai/otari/commit/2ac2702583bd5716f4386c340782b92495a2e7d6))
- **billing:** Let the billing port serve a first request without funds in [#3932](https://github.com/mozilla-ai/otari/pull/3932) by [@jigjigjig](https://github.com/jigjigjig) ([`b37dcf4`](https://github.com/mozilla-ai/otari/commit/b37dcf4a645bbc4d2b0f0263e6b40a1ec2fb2b5f))
- **cli:** Publish the otari CLI to the Snap Store in [#3966](https://github.com/mozilla-ai/otari/pull/3966) by [@tbille](https://github.com/tbille) ([`574e6a1`](https://github.com/mozilla-ai/otari/commit/574e6a19d67564c58d3ab3474fc728681d6ae14f))


### Performance

- **scripts:** Parse and walk each file once in the architecture check in [#3963](https://github.com/mozilla-ai/otari/pull/3963) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`ab790ad`](https://github.com/mozilla-ai/otari/commit/ab790ad4126594ec26f24ddda70afc10f983db5b))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.72.0...v0.73.0
## [0.72.0](https://github.com/mozilla-ai/otari/releases/tag/v0.72.0) - 2026-12-10



### Bug Fixes

- **data:** Take SQLite's write lock where a lock guards a read-then-write in [#3933](https://github.com/mozilla-ai/otari/pull/3933) by [@peteski22](https://github.com/peteski22) ([`7a3b8e3`](https://github.com/mozilla-ai/otari/commit/7a3b8e30e4225364f030faa3b0c420804083c517))
- **otari-router:** Keep a subagent's explicitly chosen model in [#3941](https://github.com/mozilla-ai/otari/pull/3941) by [@tbille](https://github.com/tbille) ([`a275afe`](https://github.com/mozilla-ai/otari/commit/a275afeea9fa87aa450d81a0a9339184e1169d44))
- **web:** Stop a horizontal swipe past a table's edge from navigating back in [#3943](https://github.com/mozilla-ai/otari/pull/3943) by [@tbille](https://github.com/tbille) ([`f665ca6`](https://github.com/mozilla-ai/otari/commit/f665ca6e129088ccc5b25b80e2a0dac32fe95619))
- **web:** Give tabs and button-styled links the 44px touch floor on phones in [#3944](https://github.com/mozilla-ai/otari/pull/3944) by [@tbille](https://github.com/tbille) ([`1b27bad`](https://github.com/mozilla-ai/otari/commit/1b27bad05ee54cd1e38a95663a470b44a952d603))
- **budgets:** Hold an inline image at an allowance, not its base64 length in [#3946](https://github.com/mozilla-ai/otari/pull/3946) by [@tbille](https://github.com/tbille) ([`07bdc8b`](https://github.com/mozilla-ai/otari/commit/07bdc8bcb2ae3123074245e2847335a81a07f166))
- **batches:** Refuse a batch with no recorded owner or workspace to non-master keys in [#3948](https://github.com/mozilla-ai/otari/pull/3948) by [@tbille](https://github.com/tbille) ([`ce1b5ce`](https://github.com/mozilla-ai/otari/commit/ce1b5ce9a74e1e4655a2e12a1ba18ebe87b6a84c))
- **cli:** Read OpenAI-shaped usage in otari import claude-code in [#3939](https://github.com/mozilla-ai/otari/pull/3939) by [@tbille](https://github.com/tbille) ([`a5a0777`](https://github.com/mozilla-ai/otari/commit/a5a0777918d61a37d641e5385c4d964437ad76f1))


### Features

- **BREAKING:** **organizations:** Decide a reinstatement from why the membership went out of force in [#3907](https://github.com/mozilla-ai/otari/pull/3907) by [@peteski22](https://github.com/peteski22) ([`b0e4873`](https://github.com/mozilla-ai/otari/commit/b0e4873992d72432205e550a324d66fb0dbaaf61))
- **cli:** Publish the otari CLI to PyPI as otari-cli in [#3923](https://github.com/mozilla-ai/otari/pull/3923) by [@jigjigjig](https://github.com/jigjigjig) ([`aa201dd`](https://github.com/mozilla-ai/otari/commit/aa201dd9d130443e12a1a0c4c70e94343df2c9ee))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.71.1...v0.72.0
## [0.71.1](https://github.com/mozilla-ai/otari/releases/tag/v0.71.1) - 2026-12-10



### Bug Fixes

- **mcp:** Refuse allowed_tools that name no tool the server offers in [#3931](https://github.com/mozilla-ai/otari/pull/3931) by [@tbille](https://github.com/tbille) ([`6825f5f`](https://github.com/mozilla-ai/otari/commit/6825f5f83d90cc8c89fdfd00181f7faee72782ef))
- **invitations:** Store full_name when accepting without a password in [#3927](https://github.com/mozilla-ai/otari/pull/3927) by [@tbille](https://github.com/tbille) ([`28be572`](https://github.com/mozilla-ai/otari/commit/28be57201fb1de747d7c28d3f02ce94e37667fd2))
- **hook:** Keep the settings file hook setup writes out of git in [#3928](https://github.com/mozilla-ai/otari/pull/3928) by [@tbille](https://github.com/tbille) ([`262b952`](https://github.com/mozilla-ai/otari/commit/262b952132bae83507b02ab3241fd624198ff285))
- **dashboard:** Show the full model id in the Playground picker in [#3929](https://github.com/mozilla-ai/otari/pull/3929) by [@tbille](https://github.com/tbille) ([`fd0980a`](https://github.com/mozilla-ai/otari/commit/fd0980ab37fd76c156e6e775d3667a88d8be02c2))
- **cli:** Accept the approval from the issuer the gateway names in [#3935](https://github.com/mozilla-ai/otari/pull/3935) by [@jigjigjig](https://github.com/jigjigjig) ([`5b27f6c`](https://github.com/mozilla-ai/otari/commit/5b27f6c95b28fe6d5a54cdb98912c0e53fde749e))


### Features

- **api:** Cap the request body size of the inference routes in [#3930](https://github.com/mozilla-ai/otari/pull/3930) by [@tbille](https://github.com/tbille) ([`5bca825`](https://github.com/mozilla-ai/otari/commit/5bca825ad94dd7271acfff2dad6153b3f0bece20))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.71.0...v0.71.1
## [0.71.0](https://github.com/mozilla-ai/otari/releases/tag/v0.71.0) - 2026-12-10



### Features

- **cli:** Add otari setup, one browser approval that configures coding tools in [#3558](https://github.com/mozilla-ai/otari/pull/3558) by [@jigjigjig](https://github.com/jigjigjig) ([`9dc70ea`](https://github.com/mozilla-ai/otari/commit/9dc70eaa33ddf7320ae6353702251a4d43f6d15c))



### New Contributors

- [@maxfunke](https://github.com/maxfunke) made their first contribution in [#3672](https://github.com/mozilla-ai/otari/pull/3672)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.70.0...v0.71.0
## [0.70.0](https://github.com/mozilla-ai/otari/releases/tag/v0.70.0) - 2026-12-10



### Bug Fixes

- **loadtest:** Stop counting foreign-key checks as a read's buffer pages in [#3911](https://github.com/mozilla-ai/otari/pull/3911) by [@peteski22](https://github.com/peteski22) ([`cb935d3`](https://github.com/mozilla-ai/otari/commit/cb935d3211fa9c187fff7080b13247f230aae5f1))
- **BREAKING:** **identity:** Refuse a password on an account a provider signs in in [#3829](https://github.com/mozilla-ai/otari/pull/3829) by [@peteski22](https://github.com/peteski22) ([`e4a242c`](https://github.com/mozilla-ai/otari/commit/e4a242ccf61a2277df0c031bc0d3c7ce1458c973))
- **identity:** Withdraw the password offer from accounts that cannot hold one in [#3830](https://github.com/mozilla-ai/otari/pull/3830) by [@peteski22](https://github.com/peteski22) ([`392caf6`](https://github.com/mozilla-ai/otari/commit/392caf64a5798ac34fe4c94d36b04dda34221316))
- **batches:** Refuse an unpriced batch when require_pricing is on by [@tbille](https://github.com/tbille) ([`c326d24`](https://github.com/mozilla-ai/otari/commit/c326d24d7746d7051ace04c74291b38a599c2014))


### Features

- **keys:** Add a global max lifetime for api keys in [#3596](https://github.com/mozilla-ai/otari/pull/3596) by [@abergeron](https://github.com/abergeron) ([`ebd0858`](https://github.com/mozilla-ai/otari/commit/ebd0858d57624e83e62fb40edf11376ae2072d5b))



### New Contributors

- [@abergeron](https://github.com/abergeron) made their first contribution in [#3596](https://github.com/mozilla-ai/otari/pull/3596)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.69.0...v0.70.0
## [0.69.0](https://github.com/mozilla-ai/otari/releases/tag/v0.69.0) - 2026-12-09



### Bug Fixes

- **loadtest:** Leave a failed read's pages uncounted, and keep the checks when a cold read cannot run in [#3888](https://github.com/mozilla-ai/otari/pull/3888) by [@daavoo](https://github.com/daavoo) ([`582aae5`](https://github.com/mozilla-ai/otari/commit/582aae5c75b79bc324487cac36b48755e4bd4f64))
- **catalog:** Keep a refreshed model detail authoritative over measured speed by [@daavoo](https://github.com/daavoo) ([`079c800`](https://github.com/mozilla-ai/otari/commit/079c800976091483b9d83e6dc3f97abbe0f2c5dc))
- **catalog:** Keep the speed request on the page when it fails in [#3887](https://github.com/mozilla-ai/otari/pull/3887) by [@daavoo](https://github.com/daavoo) ([`c8e7aeb`](https://github.com/mozilla-ai/otari/commit/c8e7aeb61726045941c59dbacd4dceb6a11ce82b))
- **auth:** Refuse an access token that asks every provider to be re-dialed by [@daavoo](https://github.com/daavoo) ([`7b9ec2a`](https://github.com/mozilla-ai/otari/commit/7b9ec2ae6e9a11aaa65d789fa471412ca81899e7))
- **auth:** Refuse a token on any read that would dial a provider by [@daavoo](https://github.com/daavoo) ([`79f8218`](https://github.com/mozilla-ai/otari/commit/79f8218f9cc261eaee5ea1ad79331259d1c33eee))
- **web:** Show a model's measured speed only once this visit asked for it in [#3893](https://github.com/mozilla-ai/otari/pull/3893) by [@daavoo](https://github.com/daavoo) ([`9d18d3f`](https://github.com/mozilla-ai/otari/commit/9d18d3f963f3c29ab4b017299732536cbf6a858f))
- **BREAKING:** **organizations:** Refuse making a membership active that nobody accepted in [#3880](https://github.com/mozilla-ai/otari/pull/3880) by [@peteski22](https://github.com/peteski22) ([`dfd5251`](https://github.com/mozilla-ai/otari/commit/dfd52515b542d8937f23e68af697ab1449fb45b1))


### Features

- **routing:** Keep a conversation on one provider in weighted pools in [#3879](https://github.com/mozilla-ai/otari/pull/3879) by [@hasangzl](https://github.com/hasangzl) ([`183614f`](https://github.com/mozilla-ai/otari/commit/183614f9dca06c336ae5ddfb8a52f5e7c9ebc0ef))


### Performance

- **BREAKING:** **catalog:** Read a model's measured speed only on request and drop its 30-day usage by [@daavoo](https://github.com/daavoo) ([`41e5358`](https://github.com/mozilla-ai/otari/commit/41e53580338f6aa83b4131e391d5d2278f2b8359))
- **catalog:** Read an offering's measured speed from its newest requests alone by [@daavoo](https://github.com/daavoo) ([`d90b976`](https://github.com/mozilla-ai/otari/commit/d90b976de748922e293c955cf58e6d1cc0e73be6))
- **catalog:** Rank an offering's speed samples in SQL, so a statement returns at most its cap in [#3892](https://github.com/mozilla-ai/otari/pull/3892) by [@daavoo](https://github.com/daavoo) ([`6fb0c09`](https://github.com/mozilla-ai/otari/commit/6fb0c09d8cce2723ddfcdb54a0629098cfc163f2))
- **loadtest:** Fewer read repeats, parallel seeding, and no extra replica starts by [@daavoo](https://github.com/daavoo) ([`65b8a14`](https://github.com/mozilla-ai/otari/commit/65b8a1429209282feb9121ad6d3f784809667193))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.68.0...v0.69.0
## [0.68.0](https://github.com/mozilla-ai/otari/releases/tag/v0.68.0) - 2026-12-09



### Bug Fixes

- **routing:** Keep operator routing writes in the caller's organization in [#3828](https://github.com/mozilla-ai/otari/pull/3828) by [@jigjigjig](https://github.com/jigjigjig) ([`3d19762`](https://github.com/mozilla-ai/otari/commit/3d1976268eff63d94a6e1063897b9fd4dcb2e266))
- **external-usage:** Accept an at sign in an imported model id in [#3841](https://github.com/mozilla-ai/otari/pull/3841) by [@jigjigjig](https://github.com/jigjigjig) ([`684173f`](https://github.com/mozilla-ai/otari/commit/684173f60b28eb71c15e81d88cf3ed174960efe0))
- **pricing:** Compare the rates block when asking whether two rates match [skip-docs] in [#3839](https://github.com/mozilla-ai/otari/pull/3839) by [@jigjigjig](https://github.com/jigjigjig) ([`e047d48`](https://github.com/mozilla-ai/otari/commit/e047d4870c0619a6ba033e5596ed2abd734aec3f))
- **responses:** Record a round's searches over a tool_usage that is not a mapping [skip-docs] in [#3840](https://github.com/mozilla-ai/otari/pull/3840) by [@jigjigjig](https://github.com/jigjigjig) ([`a9feb25`](https://github.com/mozilla-ai/otari/commit/a9feb25874320787d9efb36b9202fd05354dc5ca))
- **providers:** Read a duplicate region slug as a conflict on SQLite [skip-docs] in [#3849](https://github.com/mozilla-ai/otari/pull/3849) by [@jigjigjig](https://github.com/jigjigjig) ([`4cf9d19`](https://github.com/mozilla-ai/otari/commit/4cf9d19b69e6d719f289d094f377d2973da0d4bc))
- **org-provider-keys:** Read the key's provider before the rollback in [#3850](https://github.com/mozilla-ai/otari/pull/3850) by [@jigjigjig](https://github.com/jigjigjig) ([`b54afe6`](https://github.com/mozilla-ai/otari/commit/b54afe67544b73440367f010d6c4184060d0b55d))
- **usage:** Fill the summary series on the UTC grid for an offset window [skip-docs] in [#3853](https://github.com/mozilla-ai/otari/pull/3853) by [@jigjigjig](https://github.com/jigjigjig) ([`7b00005`](https://github.com/mozilla-ai/otari/commit/7b00005d10bf26fc75964c2e350920ac372de7ac))
- **guardrails:** Send a readable score in a refusal and the verdict header in [#3854](https://github.com/mozilla-ai/otari/pull/3854) by [@jigjigjig](https://github.com/jigjigjig) ([`bd578c2`](https://github.com/mozilla-ai/otari/commit/bd578c2696ee202d708f0fc5a63fb96acbb546fb))
- **videos:** Fetch a video's content only from an address the gateway may reach in [#3816](https://github.com/mozilla-ai/otari/pull/3816) by [@jigjigjig](https://github.com/jigjigjig) ([`eeae492`](https://github.com/mozilla-ai/otari/commit/eeae492e9111fa1ffac700ab13163bf4ebcc5143))
- **providers:** Refuse a hosted api_base with an unparseable port in [#3852](https://github.com/mozilla-ai/otari/pull/3852) by [@jigjigjig](https://github.com/jigjigjig) ([`10acece`](https://github.com/mozilla-ai/otari/commit/10acece5443c43f302c52ea3d9ec969979a6de8d))
- **bootstrap:** Degrade on a refused database connection [skip-docs] in [#3856](https://github.com/mozilla-ai/otari/pull/3856) by [@jigjigjig](https://github.com/jigjigjig) ([`d9cc2ab`](https://github.com/mozilla-ai/otari/commit/d9cc2ab1bfe56cdf3fc54c1638f2e2a5abdc40f7))
- **usage:** Read a tag key from the object's members, not a JSON path in [#3851](https://github.com/mozilla-ai/otari/pull/3851) by [@jigjigjig](https://github.com/jigjigjig) ([`6976c0d`](https://github.com/mozilla-ai/otari/commit/6976c0d0d00cd05d269173570a3118734b3c9fc2))
- **usage:** Write rows accepted while stopping in [#3858](https://github.com/mozilla-ai/otari/pull/3858) by [@jigjigjig](https://github.com/jigjigjig) ([`8f9a43a`](https://github.com/mozilla-ai/otari/commit/8f9a43a03b5752c12cc8a5e4bc009caebdf7b396))
- **model-discovery:** Keep a provider's key out of its discovery error in [#3861](https://github.com/mozilla-ai/otari/pull/3861) by [@jigjigjig](https://github.com/jigjigjig) ([`ae652d3`](https://github.com/mozilla-ai/otari/commit/ae652d37c567a850f0f3f1139b8bff6789695a75))
- **tenancy:** Read the bootstrap operator past the identity map in [#3859](https://github.com/mozilla-ai/otari/pull/3859) by [@jigjigjig](https://github.com/jigjigjig) ([`81680a5`](https://github.com/mozilla-ai/otari/commit/81680a56fe76f4cd80e92ad352e46b468cb8e144))
- **database:** Translate a PostgreSQL URL's libpq options for asyncpg in [#3855](https://github.com/mozilla-ai/otari/pull/3855) by [@jigjigjig](https://github.com/jigjigjig) ([`9ea8d1d`](https://github.com/mozilla-ai/otari/commit/9ea8d1d85e50bb1c84cad1225eca6d7ed90e78da))
- **tenancy:** Re-check the caller's role after a workspace lock wait in [#3857](https://github.com/mozilla-ai/otari/pull/3857) by [@jigjigjig](https://github.com/jigjigjig) ([`03ee7fc`](https://github.com/mozilla-ai/otari/commit/03ee7fc51aabd17b4328bba82e53c01b87b6f234))
- **streaming:** Report usage a keepalive read before the client left in [#3863](https://github.com/mozilla-ai/otari/pull/3863) by [@jigjigjig](https://github.com/jigjigjig) ([`fbe02b9`](https://github.com/mozilla-ai/otari/commit/fbe02b923b57dd241a6b9763380dd785bf5ea2cd))
- **pricing:** Bound every rate write to what its column holds in [#3862](https://github.com/mozilla-ai/otari/pull/3862) by [@jigjigjig](https://github.com/jigjigjig) ([`f1cc877`](https://github.com/mozilla-ai/otari/commit/f1cc8771cb647040ff8bfaa0d0905697925438a0))
- **budgets:** Settle a served pass-through request through a disconnect in [#3799](https://github.com/mozilla-ai/otari/pull/3799) by [@jigjigjig](https://github.com/jigjigjig) ([`1d38b6a`](https://github.com/mozilla-ai/otari/commit/1d38b6a8ae707ac09d23cfde1414bd00f84bf326))
- **budgets:** Apply the missing-usage policy to non-streamed answers in [#3832](https://github.com/mozilla-ai/otari/pull/3832) by [@jigjigjig](https://github.com/jigjigjig) ([`db4d0fd`](https://github.com/mozilla-ai/otari/commit/db4d0fdf9acec099475ba9092743f84442b6b1f4))
- **videos:** Log a provider's failure to serve a video as a warning in [#3869](https://github.com/mozilla-ai/otari/pull/3869) by [@tbille](https://github.com/tbille) ([`9ec4700`](https://github.com/mozilla-ai/otari/commit/9ec47008f7b920157c9bd6503b9e0f8aaf811bd6))
- **usage:** Refuse a usage row put to a stopped batch writer in [#3864](https://github.com/mozilla-ai/otari/pull/3864) by [@jigjigjig](https://github.com/jigjigjig) ([`f10f0c5`](https://github.com/mozilla-ai/otari/commit/f10f0c5608e7d465f734d1c543d50df944c6bbb4))
- **responses:** Bill the usage a cut bridged stream already reported in [#3865](https://github.com/mozilla-ai/otari/pull/3865) by [@jigjigjig](https://github.com/jigjigjig) ([`530e5c3`](https://github.com/mozilla-ai/otari/commit/530e5c3d8a268f903dd2b6ce4dfda3eb11b87842))
- **billing:** Finish a describe bill a dropped request lands mid-commit in in [#3870](https://github.com/mozilla-ai/otari/pull/3870) by [@jigjigjig](https://github.com/jigjigjig) ([`49b1927`](https://github.com/mozilla-ai/otari/commit/49b19272776da428be631db846396e38177e0795))
- **providers:** Never serve an organization's vertex key on the deployment's google identity in [#3866](https://github.com/mozilla-ai/otari/pull/3866) by [@jigjigjig](https://github.com/jigjigjig) ([`ad0d3ba`](https://github.com/mozilla-ai/otari/commit/ad0d3ba93cd783084202f26cf9c50b221dcba493))
- **keys:** Refuse demoting a service key that has live end users in [#3868](https://github.com/mozilla-ai/otari/pull/3868) by [@jigjigjig](https://github.com/jigjigjig) ([`4ff5e99`](https://github.com/mozilla-ai/otari/commit/4ff5e994485f709b4f4a7a2f4fc65bd5054f090f))
- **budgets:** Settle a request that holds nothing once [skip-docs] in [#3873](https://github.com/mozilla-ai/otari/pull/3873) by [@jigjigjig](https://github.com/jigjigjig) ([`3fc9896`](https://github.com/mozilla-ai/otari/commit/3fc98960928c628311a9fcc1819a2796ce46fbe8))
- **routing:** Skip an unpriced candidate, not the whole policy in [#3500](https://github.com/mozilla-ai/otari/pull/3500) by [@hitakshiA](https://github.com/hitakshiA) ([`64c8d57`](https://github.com/mozilla-ai/otari/commit/64c8d57d2afb1b57b3b3f3ccad1178c672bc12b0))
- **files:** Read a produced file back with its request's credential in [#3540](https://github.com/mozilla-ai/otari/pull/3540) by [@hitakshiA](https://github.com/hitakshiA) ([`e180d55`](https://github.com/mozilla-ai/otari/commit/e180d55a0678cf1e95bb1975aab81e77fd147291))
- **pricing:** Bill image output tokens at the image output price in [#3496](https://github.com/mozilla-ai/otari/pull/3496) by [@hitakshiA](https://github.com/hitakshiA) ([`d752676`](https://github.com/mozilla-ai/otari/commit/d7526769aed83b7ff0127d5fa2b792086a287bb7))
- **tools:** Keep a forced tool_choice until a caller's own tool runs in [#3499](https://github.com/mozilla-ai/otari/pull/3499) by [@hitakshiA](https://github.com/hitakshiA) ([`e85a779`](https://github.com/mozilla-ai/otari/commit/e85a7794bd6f5c389440acca77134484c48bfac7))
- **tinfoil:** Relay a rate-limit delay and hold no output for embeddings in [#3781](https://github.com/mozilla-ai/otari/pull/3781) by [@agpituk](https://github.com/agpituk) ([`7d7746d`](https://github.com/mozilla-ai/otari/commit/7d7746d973eb36723f9e1520bd8c480196b3a7f0))
- **tinfoil:** List its models when its key is added, as for any provider in [#3792](https://github.com/mozilla-ai/otari/pull/3792) by [@agpituk](https://github.com/agpituk) ([`589f9fc`](https://github.com/mozilla-ai/otari/commit/589f9fc391ca68b7156839496617ddf85018139a))


### Features

- **routing:** Take a bare catalog slug as a pi candidate in [#3871](https://github.com/mozilla-ai/otari/pull/3871) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`06e4659`](https://github.com/mozilla-ai/otari/commit/06e4659006e546e7c31657076252bcb1608edc16))
- **metrics:** Gate /metrics behind a metrics:read API key scope in [#3874](https://github.com/mozilla-ai/otari/pull/3874) by [@tbille](https://github.com/tbille) ([`e85ee76`](https://github.com/mozilla-ai/otari/commit/e85ee769e52695d0b21899f031fade1f36278bca))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.67.0...v0.68.0
## [0.67.0](https://github.com/mozilla-ai/otari/releases/tag/v0.67.0) - 2026-12-07



### Bug Fixes

- **code-execution:** Keep the sandbox credential out of transport errors [skip-docs] in [#3819](https://github.com/mozilla-ai/otari/pull/3819) by [@jigjigjig](https://github.com/jigjigjig) ([`0be338a`](https://github.com/mozilla-ai/otari/commit/0be338a9ab26d3dacf60a317cd2c688cff758001))
- **batches:** Redact the provider error stored on a failed batch create in [#3820](https://github.com/mozilla-ai/otari/pull/3820) by [@jigjigjig](https://github.com/jigjigjig) ([`0b0b000`](https://github.com/mozilla-ai/otari/commit/0b0b0005275b26f16c5bd85563fced85b3ac9307))
- **messages:** Bill every round of a streamed MCP tool loop in [#3787](https://github.com/mozilla-ai/otari/pull/3787) by [@jigjigjig](https://github.com/jigjigjig) ([`f88b0a1`](https://github.com/mozilla-ai/otari/commit/f88b0a141906a54e58fe4251b4cfeca30370c568))
- **tools:** Price a tool past the distinct name cap under its own row [skip-docs] in [#3822](https://github.com/mozilla-ai/otari/pull/3822) by [@jigjigjig](https://github.com/jigjigjig) ([`2c6b6f8`](https://github.com/mozilla-ai/otari/commit/2c6b6f8eb8d0163f53dee6f211fd9b739c83dd13))
- **videos:** Serve a completion returned only inline by asking the provider again in [#3814](https://github.com/mozilla-ai/otari/pull/3814) by [@jigjigjig](https://github.com/jigjigjig) ([`da5ec20`](https://github.com/mozilla-ai/otari/commit/da5ec208452f1f1d9afd55d457fd494db44ba84b))
- **messages:** Bill a non-streamed tool round that sent no iterations [skip-docs] in [#3825](https://github.com/mozilla-ai/otari/pull/3825) by [@jigjigjig](https://github.com/jigjigjig) ([`1ab6e7b`](https://github.com/mozilla-ai/otari/commit/1ab6e7be06e47e23c07cb0cfe98ed47816bec1bd))
- **otlp:** Book usage from a free-text session label or a backwards span in [#3824](https://github.com/mozilla-ai/otari/pull/3824) by [@jigjigjig](https://github.com/jigjigjig) ([`6baf2f4`](https://github.com/mozilla-ai/otari/commit/6baf2f426a6a3da0f451660cd4b6f265d79b867f))
- **responses:** Bill the hidden rounds of a tool loop [skip-docs] in [#3821](https://github.com/mozilla-ai/otari/pull/3821) by [@jigjigjig](https://github.com/jigjigjig) ([`23779eb`](https://github.com/mozilla-ai/otari/commit/23779eb07aa92f1deec30a24a2db8d980babaaf1))
- **web:** Size a toolbar's search box with the field family by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`b565682`](https://github.com/mozilla-ai/otari/commit/b5656828fe741bc0138077212db1092dc6129826))
- **files:** Refuse an unknown file id nested in a tool result in [#3797](https://github.com/mozilla-ai/otari/pull/3797) by [@jigjigjig](https://github.com/jigjigjig) ([`89e2a0e`](https://github.com/mozilla-ai/otari/commit/89e2a0e827fdcb1877400b3fd2ea23ef54144007))
- **tools:** Charge a direct search or fetch the client dropped after the provider answered [skip-docs] in [#3817](https://github.com/mozilla-ai/otari/pull/3817) by [@jigjigjig](https://github.com/jigjigjig) ([`bd950d8`](https://github.com/mozilla-ai/otari/commit/bd950d8e1eb83cbe6fe27b43d38e0c3103cb8991))
- **users:** Scope an end user to its owner's service key organization [skip-docs] in [#3836](https://github.com/mozilla-ai/otari/pull/3836) by [@jigjigjig](https://github.com/jigjigjig) ([`e2fe56d`](https://github.com/mozilla-ai/otari/commit/e2fe56d9c4a80545305ab4997a764104ce8aa4f2))
- **files:** Leave a file alone whose upload lands during the sweep in [#3837](https://github.com/mozilla-ai/otari/pull/3837) by [@jigjigjig](https://github.com/jigjigjig) ([`8000199`](https://github.com/mozilla-ai/otari/commit/8000199dbd941ce9d480d8986f9c6b8a38a0a353))
- **BREAKING:** **billing:** Charge every deployment-paid call, including jobs nobody reads back in [#3827](https://github.com/mozilla-ai/otari/pull/3827) by [@tbille](https://github.com/tbille) ([`8592da0`](https://github.com/mozilla-ai/otari/commit/8592da0a4712f5e328d91b4e87f047e8d30daecc))


### Features

- **auth:** Let an edition ask email signup to pass a challenge in [#3823](https://github.com/mozilla-ai/otari/pull/3823) by [@tbille](https://github.com/tbille) ([`16f6618`](https://github.com/mozilla-ai/otari/commit/16f66189a6c0726264c11a5c41e023c650034f26))
- **web:** Open api keys on your own, with all keys and a name search in [#3833](https://github.com/mozilla-ai/otari/pull/3833) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`51222e3`](https://github.com/mozilla-ai/otari/commit/51222e387ad3d01fb7e291709045a91134f6b2b5))
- **BREAKING:** **organizations:** Remove adding a member without an invitation in [#3782](https://github.com/mozilla-ai/otari/pull/3782) by [@peteski22](https://github.com/peteski22) ([`9e21b5d`](https://github.com/mozilla-ai/otari/commit/9e21b5d82bbc3dd37f639822540a96bc07717d0b))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.66.0...v0.67.0
## [0.66.0](https://github.com/mozilla-ai/otari/releases/tag/v0.66.0) - 2026-12-07



### Bug Fixes

- **BREAKING:** **identity:** Reach only the account a provider sign-in is the way into in [#3635](https://github.com/mozilla-ai/otari/pull/3635) by [@peteski22](https://github.com/peteski22) ([`1ce153e`](https://github.com/mozilla-ai/otari/commit/1ce153e79cb15d407138aa9e219306ba01e03d4c))
- **routing:** Keep a session on its provider through a slow start by [@daavoo](https://github.com/daavoo) ([`9688074`](https://github.com/mozilla-ai/otari/commit/968807450a3872a49f715cf6981076d408112544))
- **routing:** Keep a slow session off an own key that is still failing by [@daavoo](https://github.com/daavoo) ([`6584f49`](https://github.com/mozilla-ai/otari/commit/6584f49e5aca5fe2490d6c5a8f227e8f3eb34d12))
- **routing:** Let a slow success end an earlier failure cooldown in [#3773](https://github.com/mozilla-ai/otari/pull/3773) by [@daavoo](https://github.com/daavoo) ([`4b8d932`](https://github.com/mozilla-ai/otari/commit/4b8d9320e4408322ac9ddb5e0a590c63402b522a))
- **routing:** Read the Messages route's prompt_cache_key too in [#3779](https://github.com/mozilla-ai/otari/pull/3779) by [@daavoo](https://github.com/daavoo) ([`d864a37`](https://github.com/mozilla-ai/otari/commit/d864a370f4dd410f7b5e98512e2cfe21e0c64e3b))
- **routing:** Give a conversation opening without text no digest by [@daavoo](https://github.com/daavoo) ([`3dd058e`](https://github.com/mozilla-ai/otari/commit/3dd058ebed875ab35b966e10e857690096061e2d))
- **routing:** Give a blank conversation opening no digest, and say only text counts in [#3780](https://github.com/mozilla-ai/otari/pull/3780) by [@daavoo](https://github.com/daavoo) ([`be6b0e7`](https://github.com/mozilla-ai/otari/commit/be6b0e75c6a0b7a8360f0d4bd73771f99658d464))
- **identity:** Match an API key owner by the address its provider asserted in [#3785](https://github.com/mozilla-ai/otari/pull/3785) by [@jigjigjig](https://github.com/jigjigjig) ([`4bdebf7`](https://github.com/mozilla-ai/otari/commit/4bdebf7f3bcda95c15ac8c02afd8cc3c388e37c7))
- **budgets:** Charge and release a hold whose user was deleted mid-request in [#3786](https://github.com/mozilla-ai/otari/pull/3786) by [@jigjigjig](https://github.com/jigjigjig) ([`fbaa892`](https://github.com/mozilla-ai/otari/commit/fbaa892a710202b7d034c67dddfd038ea69fc8b5))
- **routing:** Keep a masked api base and the key when a subagent router is saved in [#3793](https://github.com/mozilla-ai/otari/pull/3793) by [@jigjigjig](https://github.com/jigjigjig) ([`6bdd2b3`](https://github.com/mozilla-ai/otari/commit/6bdd2b3f54bcc3b8abe38a8ee4f2323796e46611))
- **pricing:** Leave a geo-less Bedrock id unpriced when its regions disagree [skip-docs] in [#3788](https://github.com/mozilla-ai/otari/pull/3788) by [@jigjigjig](https://github.com/jigjigjig) ([`6439104`](https://github.com/mozilla-ai/otari/commit/6439104f656fb335ed879bbfbff7894600d0661e))
- **providers:** Hold a key's place names to the shape of a place in [#3791](https://github.com/mozilla-ai/otari/pull/3791) by [@jigjigjig](https://github.com/jigjigjig) ([`89cc5cf`](https://github.com/mozilla-ai/otari/commit/89cc5cf33faf5c062b27b061470201901263e5db))
- **inference:** Take over a lapsed idempotency claim on sqlite in [#3796](https://github.com/mozilla-ai/otari/pull/3796) by [@jigjigjig](https://github.com/jigjigjig) ([`4e5d089`](https://github.com/mozilla-ai/otari/commit/4e5d089973d5d40d7dc104bb5d17126c2a22a7ab))
- **budgets:** Bill a service key's end user on every pass-through route in [#3790](https://github.com/mozilla-ai/otari/pull/3790) by [@jigjigjig](https://github.com/jigjigjig) ([`454901e`](https://github.com/mozilla-ai/otari/commit/454901ecfa9d8bf92633f97171f5ab78a79a4357))
- **code-execution:** Refuse a shell tool's container reference on a shared credential in [#3794](https://github.com/mozilla-ai/otari/pull/3794) by [@jigjigjig](https://github.com/jigjigjig) ([`cdc84a8`](https://github.com/mozilla-ai/otari/commit/cdc84a825b95151c170c230c67dd8e5cdca46d9e))
- **catalog:** Keep a plus tier its own model, and its own catalog id in [#3789](https://github.com/mozilla-ai/otari/pull/3789) by [@jigjigjig](https://github.com/jigjigjig) ([`f8af95e`](https://github.com/mozilla-ai/otari/commit/f8af95effa32b7ee0e2b80636ef62170b3772562))
- **videos:** Refetch a video link that expired before its download in [#3808](https://github.com/mozilla-ai/otari/pull/3808) by [@tbille](https://github.com/tbille) ([`c217c41`](https://github.com/mozilla-ai/otari/commit/c217c4188e5a4e20b5b14c6d2fcc7b82bce998f8))
- **mcp:** Clear a released organization's MCP OAuth client and user connections [skip-docs] in [#3798](https://github.com/mozilla-ai/otari/pull/3798) by [@jigjigjig](https://github.com/jigjigjig) ([`3e44486`](https://github.com/mozilla-ai/otari/commit/3e44486e2ab1116bbae638e1fe3fddb4143f2ba5))
- **fetch:** Refuse a host the built-in fetcher cannot resolve with a 400, not a 502 in [#3810](https://github.com/mozilla-ai/otari/pull/3810) by [@tbille](https://github.com/tbille) ([`1e7e39e`](https://github.com/mozilla-ai/otari/commit/1e7e39ec541f801a4287025330bc3ff77a051afc))
- **inference:** Treat an error a provider sends mid-stream as the provider's in [#3813](https://github.com/mozilla-ai/otari/pull/3813) by [@tbille](https://github.com/tbille) ([`1dea763`](https://github.com/mozilla-ai/otari/commit/1dea763b3d054434f2ea3d2b37bd411817fdf629))
- **messages:** Treat Anthropic's stream error event as the provider's status in [#3812](https://github.com/mozilla-ai/otari/pull/3812) by [@tbille](https://github.com/tbille) ([`eac4b82`](https://github.com/mozilla-ai/otari/commit/eac4b82b8e82b8c36e1be964f599725092720534))
- **routing:** Place a status-less any-llm refusal instead of logging it as unknown in [#3809](https://github.com/mozilla-ai/otari/pull/3809) by [@tbille](https://github.com/tbille) ([`65a4237`](https://github.com/mozilla-ai/otari/commit/65a42374e5b8cfbc9a56f8a76dbac544cc35bbf3))
- **chat:** Refuse a user message with no usable content as the caller's 422 in [#3811](https://github.com/mozilla-ai/otari/pull/3811) by [@tbille](https://github.com/tbille) ([`55c3da6`](https://github.com/mozilla-ai/otari/commit/55c3da6bbb74c7698a9aedb308cba711d623b541))


### Features

- **routing:** Keep turns sharing a prompt_cache_key on one provider by [@daavoo](https://github.com/daavoo) ([`879fd5f`](https://github.com/mozilla-ai/otari/commit/879fd5f9cdc06c8b76425174fc80847901093b0f))
- **routing:** Keep a conversation on one provider by its opening messages by [@daavoo](https://github.com/daavoo) ([`90fc899`](https://github.com/mozilla-ai/otari/commit/90fc8998b0d6b7a4be9a2637e2683f80f982d492))
- **billing:** Pass the calling key to the deployment-paid funds gate in [#3769](https://github.com/mozilla-ai/otari/pull/3769) by [@hasangzl](https://github.com/hasangzl) ([`dd35937`](https://github.com/mozilla-ai/otari/commit/dd359378d97691609e4f259e283eb4bfed4a9085))
- **web-search:** Let a search tool or organization search key read no pages in [#3783](https://github.com/mozilla-ai/otari/pull/3783) by [@aittalam](https://github.com/aittalam) ([`1ac0d15`](https://github.com/mozilla-ai/otari/commit/1ac0d1546fc2414885bb4cde8a194b026b4c372e))
- **auth:** Add a signup address policy port in [#3784](https://github.com/mozilla-ai/otari/pull/3784) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`9ef8fc0`](https://github.com/mozilla-ai/otari/commit/9ef8fc0d7770cb3b21c422fbfacd9dd726740b95))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.65.0...v0.66.0
## [0.65.0](https://github.com/mozilla-ai/otari/releases/tag/v0.65.0) - 2026-12-04



### Bug Fixes

- **web:** Filter API keys by selected workspace in [#3754](https://github.com/mozilla-ai/otari/pull/3754) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`1b44688`](https://github.com/mozilla-ai/otari/commit/1b446886de904598023979c05ae34bd40f11b6f2))
- **traces:** Draw session model marks bare, like the provider icon by [@jigjigjig](https://github.com/jigjigjig) ([`ab4b78e`](https://github.com/mozilla-ai/otari/commit/ab4b78eb842d1d387e52f70113bb3d404ef7f120))
- **traces:** Name the person beside the avatar on a phone's session card by [@jigjigjig](https://github.com/jigjigjig) ([`23705fc`](https://github.com/mozilla-ai/otari/commit/23705fca1fc609727c2024857071676ddfbb68c2))
- **traces:** Give each model one maker, and none to someone's own model by [@jigjigjig](https://github.com/jigjigjig) ([`1fa4d33`](https://github.com/mozilla-ai/otari/commit/1fa4d330891bea7da305a94db4b28ef35cfee93f))
- **traces:** Draw the avatar's hover ring as a shadow, and name each uncatalogued model once in [#3755](https://github.com/mozilla-ai/otari/pull/3755) by [@jigjigjig](https://github.com/jigjigjig) ([`9eee63c`](https://github.com/mozilla-ai/otari/commit/9eee63c303596de0ab5f6cb7476bb00e778b9eab))
- **routing:** Keep a harness session on its provider in [#3768](https://github.com/mozilla-ai/otari/pull/3768) by [@daavoo](https://github.com/daavoo) ([`8b954f4`](https://github.com/mozilla-ai/otari/commit/8b954f415a7a59d8702340a44bb4e8376ef6c421))
- **traces:** Read the session ids DeepSeek Harness and oh-my-pi send by [@daavoo](https://github.com/daavoo) ([`5e653a0`](https://github.com/mozilla-ai/otari/commit/5e653a08336e31bae42ea5a6d5e7c4fee10c3537))
- **traces:** Drop the DeepSeek Harness mark its users cannot turn on in [#3770](https://github.com/mozilla-ai/otari/pull/3770) by [@daavoo](https://github.com/daavoo) ([`4355310`](https://github.com/mozilla-ai/otari/commit/4355310427ca383a5bc3ce83b0e8e39f9637c6b9))


### Features

- **traces:** Mark requests served in a TEE, and count an answer the client took whole as complete in [#3760](https://github.com/mozilla-ai/otari/pull/3760) by [@agpituk](https://github.com/agpituk) ([`6e82dff`](https://github.com/mozilla-ai/otari/commit/6e82dfff7d17189c17673f68611fb693b8834863))
- **traces:** List each session's models with their names and makers by [@jigjigjig](https://github.com/jigjigjig) ([`3b2cfb2`](https://github.com/mozilla-ai/otari/commit/3b2cfb21de53a5dad94c04edad99761c6d598bc3))
- **traces:** Show each session's models in the Sessions list by [@jigjigjig](https://github.com/jigjigjig) ([`3f32959`](https://github.com/mozilla-ai/otari/commit/3f32959c2d397a7413e3695912f9bf85f57728ec))
- **traces:** List a session's models and name its person on hover by [@jigjigjig](https://github.com/jigjigjig) ([`cd93d85`](https://github.com/mozilla-ai/otari/commit/cd93d8558a8dbe7a76ed597431deeeed59ec0a98))
- **files:** Report unavailable provider-generated attachments in [#3766](https://github.com/mozilla-ai/otari/pull/3766) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`788168e`](https://github.com/mozilla-ai/otari/commit/788168ec30addd3b75340c1c7658a46137c31ee3))
- **web:** Add the router savings helpers by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`e23d205`](https://github.com/mozilla-ai/otari/commit/e23d20571b2fa8be4e95723e456a041a9a712f0a))
- **web:** Lead the routing savings page with the saving rate by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`3ede446`](https://github.com/mozilla-ai/otari/commit/3ede446147d5f45acbe1137ed1ffaa4c8171b43f))
- **web:** Say the saving rate in the home router savings line by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`66c4c94`](https://github.com/mozilla-ai/otari/commit/66c4c942fb0cd038ae9f5e803bcc63de3f9b0b95))
- **providers:** Support Verda in [#3776](https://github.com/mozilla-ai/otari/pull/3776) by [@macaab26](https://github.com/macaab26) ([`1193299`](https://github.com/mozilla-ai/otari/commit/1193299aa93ee602c4efacc5ddc579e4f1b2b296))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.64.0...v0.65.0
## [0.64.0](https://github.com/mozilla-ai/otari/releases/tag/v0.64.0) - 2026-12-03



### Bug Fixes

- **inference:** Omit prompt_cache_key for providers without support in [#3750](https://github.com/mozilla-ai/otari/pull/3750) by [@daavoo](https://github.com/daavoo) ([`d935553`](https://github.com/mozilla-ai/otari/commit/d935553affc54c356a9a83e57ec4a3703f6abb58))
- **tinfoil:** Bill usage that arrives after the client hangs up, and wait longer to connect in [#3751](https://github.com/mozilla-ai/otari/pull/3751) by [@agpituk](https://github.com/agpituk) ([`33ed72f`](https://github.com/mozilla-ai/otari/commit/33ed72fab5ab42b7b5f9c8932e66f6be308151b5))
- **auth:** Stop the API keys of accounts the email blocklist matches in [#3691](https://github.com/mozilla-ai/otari/pull/3691) by [@hasangzl](https://github.com/hasangzl) ([`c46a9e9`](https://github.com/mozilla-ai/otari/commit/c46a9e9d8c48e80d1c2736679180b88a9b3486c4))


### Features

- **files:** Stage uploads in OpenAI Code Interpreter in [#3733](https://github.com/mozilla-ai/otari/pull/3733) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`8892655`](https://github.com/mozilla-ai/otari/commit/8892655b5ee04f8b38ac6e4f1283a4fc5fbf2589))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.63.0...v0.64.0
## [0.63.0](https://github.com/mozilla-ai/otari/releases/tag/v0.63.0) - 2026-12-03



### Bug Fixes

- **pricing:** Apply the models.dev batch price to batch lines by [@jigjigjig](https://github.com/jigjigjig) ([`88c035f`](https://github.com/mozilla-ai/otari/commit/88c035f7c0d6ce955362ac25dd493a945b9b423f))
- **release:** Find the draft Release with gh release view, which the REST list can miss in [#3736](https://github.com/mozilla-ai/otari/pull/3736) by [@jigjigjig](https://github.com/jigjigjig) ([`4ad892f`](https://github.com/mozilla-ai/otari/commit/4ad892f483626bfc881ba9f8a8614ad6234c1928))
- **tinfoil:** Keep Tinfoil out of the catalog and hosted dispatch outside the relay in [#3738](https://github.com/mozilla-ai/otari/pull/3738) by [@agpituk](https://github.com/agpituk) ([`2b7f6d4`](https://github.com/mozilla-ai/otari/commit/2b7f6d4bddc80af2fa798d6ee5528a7e86d773d0))
- **budgets:** Keep a ceiling's scope and budget inside the caller's organization in [#3694](https://github.com/mozilla-ai/otari/pull/3694) by [@daavoo](https://github.com/daavoo) ([`17d0bcb`](https://github.com/mozilla-ai/otari/commit/17d0bcbaade7d69c4ffc38292f0eacc3c88fa017))
- **messages:** Drop safeguards for models bridged to chat completions in [#3676](https://github.com/mozilla-ai/otari/pull/3676) by [@daavoo](https://github.com/daavoo) ([`9d21f52`](https://github.com/mozilla-ai/otari/commit/9d21f52d8d865f1fbdb5d14adea4a0d381a085a2))
- **ci:** Repair the dashboard lockfile check and explain its failure in [#3742](https://github.com/mozilla-ai/otari/pull/3742) by [@claude[bot]](https://github.com/claude[bot]) ([`4205ba6`](https://github.com/mozilla-ai/otari/commit/4205ba601dfa7d47d00be0461820158bc0e14b0c))
- **routing:** Accept a catalog id as a pi candidate by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4ec60c2`](https://github.com/mozilla-ai/otari/commit/4ec60c2a21b4a0176bde8bafa43cb72df5f15ab8))
- **routing:** Price a subagent outcome that names a catalog id in [#3747](https://github.com/mozilla-ai/otari/pull/3747) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`836e512`](https://github.com/mozilla-ai/otari/commit/836e512eee301283732ac79628e46010146de79d))


### Features

- Let members see the spend limit set on them in [#3734](https://github.com/mozilla-ai/otari/pull/3734) by [@jigjigjig](https://github.com/jigjigjig) ([`a75f4e9`](https://github.com/mozilla-ai/otari/commit/a75f4e9cf54ccf311eb493264a02019c675d65e6))
- **auth:** Accept the terms with the press, under a notice, instead of a checkbox in [#3735](https://github.com/mozilla-ai/otari/pull/3735) by [@jigjigjig](https://github.com/jigjigjig) ([`8835b51`](https://github.com/mozilla-ai/otari/commit/8835b51d812bb09949ab5dbd329469a542f40ea6))
- **tinfoil:** Group relayed requests by session, with traces that hold no content in [#3729](https://github.com/mozilla-ai/otari/pull/3729) by [@agpituk](https://github.com/agpituk) ([`a6961d2`](https://github.com/mozilla-ai/otari/commit/a6961d2437e7fb38c49fefd7206e926f5e7065f1))
- **usage:** Record Otari's time before dispatch on each usage row in [#3688](https://github.com/mozilla-ai/otari/pull/3688) by [@daavoo](https://github.com/daavoo) ([`7313747`](https://github.com/mozilla-ai/otari/commit/7313747ea3ffbf971c7c462eb4885da59e9687e0))
- **models:** List private offerings beside the models they serve in [#3745](https://github.com/mozilla-ai/otari/pull/3745) by [@agpituk](https://github.com/agpituk) ([`a1aea66`](https://github.com/mozilla-ai/otari/commit/a1aea6664d9980a8f7e3bf0ac5b4a78dc29f3aa2))
- **web:** Show the pi setup steps on the savings empty state by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`b900bea`](https://github.com/mozilla-ai/otari/commit/b900bea100bcf29c95dccc9e5f36d76a3a9f162f))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.62.0...v0.63.0
## [0.62.0](https://github.com/mozilla-ai/otari/releases/tag/v0.62.0) - 2026-12-02



### Bug Fixes

- **identity:** Order account deletion locks like issuance in [#3681](https://github.com/mozilla-ai/otari/pull/3681) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`0210637`](https://github.com/mozilla-ai/otari/commit/0210637941d7be4d45f9d6cb43537716e9984f2b))
- Refresh membership state under the organization lock in [#3682](https://github.com/mozilla-ai/otari/pull/3682) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`f715ee5`](https://github.com/mozilla-ai/otari/commit/f715ee51b8ad06c50bc20739d97e9499856458f3))
- **hook:** Match command gates against the whole shell command in [#3609](https://github.com/mozilla-ai/otari/pull/3609) by [@fuadsn](https://github.com/fuadsn) ([`0536360`](https://github.com/mozilla-ai/otari/commit/0536360c5a1b1ddc3301175f2355ed7765bf3784))
- **web:** Hold layout steady while pages load in [#3724](https://github.com/mozilla-ai/otari/pull/3724) by [@jigjigjig](https://github.com/jigjigjig) ([`da58a2b`](https://github.com/mozilla-ai/otari/commit/da58a2bb6d817ceaa7ed93556bdd52f0eec00a00))
- **catalog:** Keep a first start quiet when models.dev names a price condition Otari does not know in [#3723](https://github.com/mozilla-ai/otari/pull/3723) by [@jigjigjig](https://github.com/jigjigjig) ([`47e5e10`](https://github.com/mozilla-ai/otari/commit/47e5e103c61362bb1c952870070ca70ae3a1c148))
- **providers:** Serve a hosted provider's models once default pricing prices them in [#3720](https://github.com/mozilla-ai/otari/pull/3720) by [@jigjigjig](https://github.com/jigjigjig) ([`40129b0`](https://github.com/mozilla-ai/otari/commit/40129b0b9e5deec8db05e42cbbb2e8358a68122c))
- Send the calls to otari.ai through the proxy the environment names in [#3725](https://github.com/mozilla-ai/otari/pull/3725) by [@jigjigjig](https://github.com/jigjigjig) ([`bb748bd`](https://github.com/mozilla-ai/otari/commit/bb748bdccd62334f94c98a4e6356d6ed5cdeb77b))
- **first-run:** Open the full-page first run only for an organization that has never sent a request in [#3726](https://github.com/mozilla-ai/otari/pull/3726) by [@jigjigjig](https://github.com/jigjigjig) ([`e5f6360`](https://github.com/mozilla-ai/otari/commit/e5f63603347de9fc5192bba7e0dc51043c44b082))
- **providers:** Give the welcome card the real API base URL and walk the docs through the first-run page in [#3727](https://github.com/mozilla-ai/otari/pull/3727) by [@jigjigjig](https://github.com/jigjigjig) ([`62d7f3f`](https://github.com/mozilla-ai/otari/commit/62d7f3f010c0d3c6b7026d2f276ee1652b58656c))


### Features

- **BREAKING:** **tools:** Bound what a scraping search tool can cost per call in [#3689](https://github.com/mozilla-ai/otari/pull/3689) by [@aittalam](https://github.com/aittalam) ([`4867fdf`](https://github.com/mozilla-ai/otari/commit/4867fdf9c153dd92a0005bb5639d5b611e8a0a41))
- **routing:** Move router savings under Routing as a Savings tab in [#3715](https://github.com/mozilla-ai/otari/pull/3715) by [@jigjigjig](https://github.com/jigjigjig) ([`3c8149a`](https://github.com/mozilla-ai/otari/commit/3c8149a6e659f1bdf30e62f0542abe627bc25289))
- **organizations:** Let an organization decide whether private inference is allowed in [#3683](https://github.com/mozilla-ai/otari/pull/3683) by [@agpituk](https://github.com/agpituk) ([`f6de63a`](https://github.com/mozilla-ai/otari/commit/f6de63aae683f7b330f49a6baa4024e1c9a32c6e))
- **tinfoil:** Relay private inference to Tinfoil enclaves without reading it in [#3684](https://github.com/mozilla-ai/otari/pull/3684) by [@agpituk](https://github.com/agpituk) ([`ba70873`](https://github.com/mozilla-ai/otari/commit/ba7087333aba77e7fed81c3f7d299202d8246d14))
- **dashboard:** Mark TEE requests on Activity and show their enclave attestation in [#3685](https://github.com/mozilla-ai/otari/pull/3685) by [@agpituk](https://github.com/agpituk) ([`6346176`](https://github.com/mozilla-ai/otari/commit/6346176ed16b3bf058edfca4da5e27f80315efaa))
- **router-savings:** Empty states that say how to set the router up in [#3717](https://github.com/mozilla-ai/otari/pull/3717) by [@jigjigjig](https://github.com/jigjigjig) ([`3c2efa5`](https://github.com/mozilla-ai/otari/commit/3c2efa5fe19bf6a3f5fadc8308c7f062e070187d))
- **web:** Add a sidebar footer seam for an edition's own control in [#3719](https://github.com/mozilla-ai/otari/pull/3719) by [@hasangzl](https://github.com/hasangzl) ([`2fcb801`](https://github.com/mozilla-ai/otari/commit/2fcb801a3cf1f3dc3bcae653c16ff05077683e50))



### New Contributors

- [@fuadsn](https://github.com/fuadsn) made their first contribution in [#3609](https://github.com/mozilla-ai/otari/pull/3609)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.61.0...v0.62.0
## [0.61.0](https://github.com/mozilla-ai/otari/releases/tag/v0.61.0) - 2026-12-02



### Bug Fixes

- **deps:** Force glob 14.0.6 in web in [#3678](https://github.com/mozilla-ai/otari/pull/3678) by [@mgauz01](https://github.com/mgauz01) ([`aacf01f`](https://github.com/mozilla-ai/otari/commit/aacf01ff6d81e36c75cfc8d2f1ff1729fb3773f7))
- **tenancy:** Stop membership and member requests from reviving a revoked spend identity in [#3680](https://github.com/mozilla-ai/otari/pull/3680) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`b8a02e5`](https://github.com/mozilla-ai/otari/commit/b8a02e5d4fb15cb711c57575dbacfdb126608acd))
- **tenancy:** Grant an organization's only workspace when none has the default name in [#3677](https://github.com/mozilla-ai/otari/pull/3677) by [@jigjigjig](https://github.com/jigjigjig) ([`2d0f4c7`](https://github.com/mozilla-ai/otari/commit/2d0f4c705cacfa8533503cb0885531df5a72e0b5))


### Features

- **routing:** Say a candidate left out of the plan is cooling down in [#3692](https://github.com/mozilla-ai/otari/pull/3692) by [@daavoo](https://github.com/daavoo) ([`8bac328`](https://github.com/mozilla-ai/otari/commit/8bac3281ab7b0a69166f3fe2815f819d2b1f0c89))
- **web:** Full-page first run for a self-hosted gateway in [#3693](https://github.com/mozilla-ai/otari/pull/3693) by [@jigjigjig](https://github.com/jigjigjig) ([`aaaa2a2`](https://github.com/mozilla-ai/otari/commit/aaaa2a24f7019bede54d252ec6cfcb63790ea923))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.60.0...v0.61.0
## [0.60.0](https://github.com/mozilla-ai/otari/releases/tag/v0.60.0) - 2026-12-01



### Features

- **inference:** Let the country gate hold more than one account country by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`0e42f68`](https://github.com/mozilla-ai/otari/commit/0e42f68323ce513cedc9304be56646a2ccbdd185))
- **BREAKING:** **inference:** Let the account country port answer with a set by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`f18e773`](https://github.com/mozilla-ai/otari/commit/f18e7736118da614d8a43f524882e91172b1296a))
- **web:** Simplify the dashboard sidebar in [#3630](https://github.com/mozilla-ai/otari/pull/3630) by [@jigjigjig](https://github.com/jigjigjig) ([`836d283`](https://github.com/mozilla-ai/otari/commit/836d283a864a453c816b009c31be054c0cae36c7))
- **web:** Rename Rules to Guardrails, one band per type in [#3631](https://github.com/mozilla-ai/otari/pull/3631) by [@jigjigjig](https://github.com/jigjigjig) ([`9752d5c`](https://github.com/mozilla-ai/otari/commit/9752d5cfdda6b460be550c08715be3661b1dbcd5))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.59.1...v0.60.0
## [0.59.1](https://github.com/mozilla-ai/otari/releases/tag/v0.59.1) - 2026-12-01



### Bug Fixes

- **tenancy:** Keep stored credentials with the URL they were entered for by [@macaab26](https://github.com/macaab26) ([`cde34eb`](https://github.com/mozilla-ai/otari/commit/cde34eb44191a1fc3024b3a4cf4abe0f6d0658cd))
- **guardrails:** Hold what tenants send the deployment guardrails service to its catalog by [@macaab26](https://github.com/macaab26) ([`3b183f0`](https://github.com/mozilla-ai/otari/commit/3b183f0da208c66263f71a7f0ac2814473c7d9c7))
- **activation:** Keep the setup guide's key within its holder's access by [@macaab26](https://github.com/macaab26) ([`afbafce`](https://github.com/mozilla-ai/otari/commit/afbafce8cb6f40c17cc14641bf5ef036e3745441))


### Features

- **providers:** Flag hosted models the provider no longer lists by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`d2798f5`](https://github.com/mozilla-ai/otari/commit/d2798f57cca7cb682a2610b2593c2a55f676d7b9))
- **providers:** Switch off a hosted model after three missed listings by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`55d9665`](https://github.com/mozilla-ai/otari/commit/55d96658332cfbede7622479aa008c043e6290d7))
- **providers:** Remove all delisted hosted models in one call by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`15203da`](https://github.com/mozilla-ai/otari/commit/15203da31258d127770c6777146e72e3c05121fe))
- **web:** Show and remove delisted hosted models by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`ca6d744`](https://github.com/mozilla-ai/otari/commit/ca6d744d111ef0535f072d62939b27bc32f5d5fc))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.59.0...v0.59.1
## [0.59.0](https://github.com/mozilla-ai/otari/releases/tag/v0.59.0) - 2026-12-01



### Bug Fixes

- **BREAKING:** **config:** One definition of this deployment's own addresses in [#3608](https://github.com/mozilla-ai/otari/pull/3608) by [@peteski22](https://github.com/peteski22) ([`39dd0ee`](https://github.com/mozilla-ai/otari/commit/39dd0ee3391e87af05f61efe4f3ced7afb0be2e1))
- Let a key's model allow-list name an organization key by its slug in [#3607](https://github.com/mozilla-ai/otari/pull/3607) by [@daavoo](https://github.com/daavoo) ([`efe4f26`](https://github.com/mozilla-ai/otari/commit/efe4f265fceb909310efee6216b30be648fc9340))
- **routing:** Rank unserved models last, for longer while missing in [#3583](https://github.com/mozilla-ai/otari/pull/3583) by [@hasangzl](https://github.com/hasangzl) ([`e1d7081`](https://github.com/mozilla-ai/otari/commit/e1d7081489ca337e02d633a4ac7d03158632efff))
- **hook:** Keep --repo-only when re-running hook setup in [#3495](https://github.com/mozilla-ai/otari/pull/3495) ([`b39efe8`](https://github.com/mozilla-ai/otari/commit/b39efe8e13d9656aecfd1f1ae0372b1f9e6db8b9))
- **models:** Describe a model served on an OpenAI-compatible key in [#3617](https://github.com/mozilla-ai/otari/pull/3617) by [@daavoo](https://github.com/daavoo) ([`0e8d64e`](https://github.com/mozilla-ai/otari/commit/0e8d64e70b986931520287383bb627ed4ee85c0a))
- **tools:** Refuse an unserved provider before its metadata is read by [@daavoo](https://github.com/daavoo) ([`e07d652`](https://github.com/mozilla-ai/otari/commit/e07d6528f7ad322966de3d9f4932bd60ed9b0c22))
- **invitations:** Tell the inviter who has to prove a recorded address in [#3626](https://github.com/mozilla-ai/otari/pull/3626) by [@daavoo](https://github.com/daavoo) ([`27af719`](https://github.com/mozilla-ai/otari/commit/27af719797114822f5d91e65de446412e3054d80))
- **routing:** Log why a failed attempt failed in [#3469](https://github.com/mozilla-ai/otari/pull/3469) by [@hasangzl](https://github.com/hasangzl) ([`b51d396`](https://github.com/mozilla-ai/otari/commit/b51d3961423c509f57f0678a503483795d4b4e67))
- **mcp:** Report a server that fails on and off as degraded, not healthy in [#3614](https://github.com/mozilla-ai/otari/pull/3614) by [@hasangzl](https://github.com/hasangzl) ([`225048b`](https://github.com/mozilla-ai/otari/commit/225048beb4e1a4647f88c8a0c0fa63f1f0bf0af1))
- Stop one organization crowding out others in MCP checks and sticky routing in [#3511](https://github.com/mozilla-ai/otari/pull/3511) by [@hasangzl](https://github.com/hasangzl) ([`e4e2086`](https://github.com/mozilla-ai/otari/commit/e4e208607878957b0b6a52d7f7360441170900bd))
- **routing:** Cool an offering whose stream is slow to start in [#3633](https://github.com/mozilla-ai/otari/pull/3633) by [@hasangzl](https://github.com/hasangzl) ([`bcf4b5f`](https://github.com/mozilla-ai/otari/commit/bcf4b5fcd39880d7fbf24510edbd1efd0742f05e))
- **activity:** Label the left-out list for assistive tech by [@daavoo](https://github.com/daavoo) ([`c178646`](https://github.com/mozilla-ai/otari/commit/c1786462ba83d35690595066b48550fce7facd30))
- **routing:** Keep a decline only when the router was actually asked by [@daavoo](https://github.com/daavoo) ([`1822ee0`](https://github.com/mozilla-ai/otari/commit/1822ee06e0f3f910664ebc78e053a34226091fde))
- **routing:** Keep the exception out of a stored, tenant-readable detail by [@daavoo](https://github.com/daavoo) ([`c5a6c6c`](https://github.com/mozilla-ai/otari/commit/c5a6c6ccee9afffe6d044d896f36db5d3c20c473))
- **routing:** Stop echoing the resolver's exception in a dropped detail by [@daavoo](https://github.com/daavoo) ([`66055f2`](https://github.com/mozilla-ai/otari/commit/66055f251bdf1cf7079317fb9f4d1f589ad24a36))
- **migrations:** Chain the routing-plan column after the current head by [@daavoo](https://github.com/daavoo) ([`50aecf3`](https://github.com/mozilla-ai/otari/commit/50aecf37256a1ed60f7712d0165d5708316c7f8a))
- **models:** Keep a disabled reasoning override out of the listing in [#3625](https://github.com/mozilla-ai/otari/pull/3625) by [@daavoo](https://github.com/daavoo) ([`177c359`](https://github.com/mozilla-ai/otari/commit/177c359bbdf0d6339c25f16838760fcb6c417c10))
- **any-search,any-fetch:** Address review on the Firecrawl adapters by [@JuampiHernandez](https://github.com/JuampiHernandez) ([`9aabd0c`](https://github.com/mozilla-ai/otari/commit/9aabd0cdf3439ec678e883ea780af626613ac75b))
- **any-search:** SearchApi rejects a non-string error and a null snippet by [@gabsferreira](https://github.com/gabsferreira) ([`976c52d`](https://github.com/mozilla-ai/otari/commit/976c52d697593a16f34361659aa7e0ac8a78ff79))
- **inference:** Scope Azure end-user fields by model by [@daavoo](https://github.com/daavoo) ([`5f8e3d8`](https://github.com/mozilla-ai/otari/commit/5f8e3d843bfc8b7d2e675c63e05d46b19a7b997b))
- **inference:** Carry the end-user field override through the Responses bridge in [#3647](https://github.com/mozilla-ai/otari/pull/3647) by [@daavoo](https://github.com/daavoo) ([`cf23ddb`](https://github.com/mozilla-ai/otari/commit/cf23ddb81461d8da17a11f7d48647f03b75287dd))
- **BREAKING:** **tools:** Allowlist tenant provider options by [@daavoo](https://github.com/daavoo) ([`9ba9198`](https://github.com/mozilla-ai/otari/commit/9ba91980926b4ff46cb34bd011484caaf34995b0))


### Features

- Serve an MCP server at /mcp, read with personal access tokens in [#3571](https://github.com/mozilla-ai/otari/pull/3571) by [@daavoo](https://github.com/daavoo) ([`642399b`](https://github.com/mozilla-ai/otari/commit/642399be06025a22fd0e750a18efc504ce766979))
- **dashboard:** Set body text in Inter in [#3611](https://github.com/mozilla-ai/otari/pull/3611) by [@hasangzl](https://github.com/hasangzl) ([`08a94fa`](https://github.com/mozilla-ai/otari/commit/08a94fa245bf9e31321224f9a0991305a189a9c1))
- **traces:** Record why a gateway-run tool call failed in [#3612](https://github.com/mozilla-ai/otari/pull/3612) by [@hasangzl](https://github.com/hasangzl) ([`1ff31ed`](https://github.com/mozilla-ai/otari/commit/1ff31ed8ae15f36be6af717cabab3ae413716aa6))
- **mcp:** Keep each server's tool listing so discovery stops reconnecting in [#3615](https://github.com/mozilla-ai/otari/pull/3615) by [@hasangzl](https://github.com/hasangzl) ([`7fcabbd`](https://github.com/mozilla-ai/otari/commit/7fcabbd7d38976c7efd0f7fbec5578429c368937))
- **tools:** Add the schema for organization MCP servers in [#3387](https://github.com/mozilla-ai/otari/pull/3387) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`436095b`](https://github.com/mozilla-ai/otari/commit/436095bddb036701b0a2adb87c7755ed708fba96))
- **tools:** Resolve organization MCP servers in each workspace in [#3390](https://github.com/mozilla-ai/otari/pull/3390) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`ca6cb5d`](https://github.com/mozilla-ai/otari/commit/ca6cb5ddbe368302628dc445c27287d3e91a5879))
- **mail:** A development mail sink, started by make dev in [#3616](https://github.com/mozilla-ai/otari/pull/3616) by [@peteski22](https://github.com/peteski22) ([`07ab0be`](https://github.com/mozilla-ai/otari/commit/07ab0be7041063506a99d3631e239c3958de05fb))
- **files:** Cap the bytes and uploads one workspace may hold in [#3610](https://github.com/mozilla-ai/otari/pull/3610) by [@hasangzl](https://github.com/hasangzl) ([`34cebae`](https://github.com/mozilla-ai/otari/commit/34cebae8e3ac8af589877c2986043d250c8e00a9))
- **tools:** Let an organization add MCP servers for every workspace in [#3394](https://github.com/mozilla-ai/otari/pull/3394) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`668b1d9`](https://github.com/mozilla-ai/otari/commit/668b1d927c603ed112bef5b081ffeba390ae6ef5))
- **tools:** Show an organization's MCP servers in each workspace in [#3396](https://github.com/mozilla-ai/otari/pull/3396) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`b899883`](https://github.com/mozilla-ai/otari/commit/b899883f8fe3cedf933c88594d6aabcf9c633a6e))
- **BREAKING:** **identity:** Ask an invitation link whether it entitles an account in [#3618](https://github.com/mozilla-ai/otari/pull/3618) by [@peteski22](https://github.com/peteski22) ([`40b0c1b`](https://github.com/mozilla-ai/otari/commit/40b0c1bce848a72c2d6c9319f1482dbc5b9b1464))
- **BREAKING:** **mail:** Deliver every message or send none in [#3634](https://github.com/mozilla-ai/otari/pull/3634) by [@peteski22](https://github.com/peteski22) ([`5ae6c82`](https://github.com/mozilla-ai/otari/commit/5ae6c829f4fc889d2120096defd46036bb8d3e18))
- **usage:** Record why a routing plan left a candidate out by [@daavoo](https://github.com/daavoo) ([`a8c20be`](https://github.com/mozilla-ai/otari/commit/a8c20be33685f7bfdaf7f5f8b5f15ac255d4f3d6))
- **routing:** Compile a policy as a chosen key, and show its split in [#3619](https://github.com/mozilla-ai/otari/pull/3619) by [@daavoo](https://github.com/daavoo) ([`071e61c`](https://github.com/mozilla-ai/otari/commit/071e61c84f57cbd94c3529684548dd0d5312eab6))
- **tools:** Fold workspace copies into org MCP servers in [#3399](https://github.com/mozilla-ai/otari/pull/3399) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`2f6adc5`](https://github.com/mozilla-ai/otari/commit/2f6adc54ffcff219ab3a75cfe2ae8385026198e7))
- **models:** List a model's reasoning efforts and default by [@daavoo](https://github.com/daavoo) ([`7f60733`](https://github.com/mozilla-ai/otari/commit/7f60733583741de1507cd63aac4662f453df9bc5))
- **any-search:** Add the SpecStream adapter by [@Specstreamai](https://github.com/Specstreamai) ([`960fe2a`](https://github.com/mozilla-ai/otari/commit/960fe2a509d9bd0ccd7765c09394aa0307c9f6e1))
- **any-search,any-fetch:** Add the Firecrawl search and scrape adapters by [@JuampiHernandez](https://github.com/JuampiHernandez) ([`c078826`](https://github.com/mozilla-ai/otari/commit/c078826cb8511aab3ec171b5d488fa49dfd58e83))
- **any-search:** Add the SearchApi adapter by [@gabsferreira](https://github.com/gabsferreira) ([`23e29cb`](https://github.com/mozilla-ai/otari/commit/23e29cbb99cf6b1339a773cf66652f6f201bf7d4))
- **playground:** Render LaTeX math in responses in [#3651](https://github.com/mozilla-ai/otari/pull/3651) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`9ed6a4e`](https://github.com/mozilla-ai/otari/commit/9ed6a4e1925970ce912b64fab186f8148e4ab8fe))
- **sandbox:** Run code on boxd's isolated cloud machines in [#3638](https://github.com/mozilla-ai/otari/pull/3638) by [@MichielMAnalytics](https://github.com/MichielMAnalytics) ([`3f17f67`](https://github.com/mozilla-ai/otari/commit/3f17f67fdaa625d93c653ac917c7de8938abad1e))



### New Contributors

- [@MichielMAnalytics](https://github.com/MichielMAnalytics) made their first contribution in [#3638](https://github.com/mozilla-ai/otari/pull/3638)
- [@gabsferreira](https://github.com/gabsferreira) made their first contribution in [#3520](https://github.com/mozilla-ai/otari/pull/3520)
- [@JuampiHernandez](https://github.com/JuampiHernandez) made their first contribution in [#3581](https://github.com/mozilla-ai/otari/pull/3581)
- [@Specstreamai](https://github.com/Specstreamai) made their first contribution in [#3293](https://github.com/mozilla-ai/otari/pull/3293)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.58.0...v0.59.0
## [0.58.0](https://github.com/mozilla-ai/otari/releases/tag/v0.58.0) - 2026-11-26



### Bug Fixes

- Settle audited changes per transaction, so savepoints and close cannot lose or invent one in [#3576](https://github.com/mozilla-ai/otari/pull/3576) by [@daavoo](https://github.com/daavoo) ([`702565d`](https://github.com/mozilla-ai/otari/commit/702565db3fca2edfc958664ba234ae7d0e1d5f8b))
- **web:** Keep retrying the first gateway read, and redesign the boot and outage screens in [#3592](https://github.com/mozilla-ai/otari/pull/3592) by [@jigjigjig](https://github.com/jigjigjig) ([`de5f051`](https://github.com/mozilla-ai/otari/commit/de5f051602e1b4801d74882e97d27efc771b4599))
- **dashboard:** Put More filters under the Requests tab's filters, above the chart in [#3593](https://github.com/mozilla-ai/otari/pull/3593) by [@daavoo](https://github.com/daavoo) ([`6ebd536`](https://github.com/mozilla-ai/otari/commit/6ebd5364a14e3b13c3cbe5e832543d645a220e52))
- **dashboard:** Keep the hosted marker's label when the model name is long in [#3598](https://github.com/mozilla-ai/otari/pull/3598) by [@daavoo](https://github.com/daavoo) ([`924a5f6`](https://github.com/mozilla-ai/otari/commit/924a5f6a4b8c9962b1be61acac26e177f9e0752d))
- **files:** Keep the file sweep running when the files API is off by [@mufasil](https://github.com/mufasil) ([`74b03b4`](https://github.com/mozilla-ai/otari/commit/74b03b48faa67ac8678afc2ddb4e9e4a495ace22))
- **files:** Rename old keys per config source and catch only database errors at boot by [@mufasil](https://github.com/mufasil) ([`917acd6`](https://github.com/mozilla-ai/otari/commit/917acd609d0e1df290681319d775719f9785ef44))
- **files:** Read the old setting name on a directly built config and count stale copy rows at boot by [@mufasil](https://github.com/mufasil) ([`152ac68`](https://github.com/mozilla-ai/otari/commit/152ac685f9ffcefb85f999ae633e1e6c1d670881))
- **config:** Skip the old files variable once the new one is set in [#3556](https://github.com/mozilla-ai/otari/pull/3556) by [@mufasil](https://github.com/mufasil) ([`2e6f543`](https://github.com/mozilla-ai/otari/commit/2e6f543e9cf1a4cad2e9d0563116425222658d76))
- **onboarding:** Keep the update question and the connect code from showing when they should not in [#3605](https://github.com/mozilla-ai/otari/pull/3605) by [@jigjigjig](https://github.com/jigjigjig) ([`7dca545`](https://github.com/mozilla-ai/otari/commit/7dca545336cd6b730aa75da8ef14785be12002b8))


### Features

- Record who changed an audited setting, and from what, on the request span by [@daavoo](https://github.com/daavoo) ([`cca0036`](https://github.com/mozilla-ai/otari/commit/cca003679ba5c8b4e4c2f5e0b1a9ffbfb3c1a78a))
- **dashboard:** Show what hosted providers served apart from your own keys in [#3563](https://github.com/mozilla-ai/otari/pull/3563) by [@daavoo](https://github.com/daavoo) ([`b997414`](https://github.com/mozilla-ai/otari/commit/b99741495ce153048824f66e0703f9ba1e49ccba))
- **organizations:** Settle the invitation limits and build the services in [#3594](https://github.com/mozilla-ai/otari/pull/3594) by [@peteski22](https://github.com/peteski22) ([`95764c7`](https://github.com/mozilla-ai/otari/commit/95764c72b48e21c8eaf55837b7d2b7a0fe620d3e))
- **dashboard:** Let a build set the web app manifest's description in [#3603](https://github.com/mozilla-ai/otari/pull/3603) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`f30657d`](https://github.com/mozilla-ai/otari/commit/f30657d1764886b4bcbab7109e4d0ad3e8f9a917))
- **onboarding:** Show operators and members only the onboarding steps they need in [#3587](https://github.com/mozilla-ai/otari/pull/3587) by [@jigjigjig](https://github.com/jigjigjig) ([`89c5595`](https://github.com/mozilla-ai/otari/commit/89c55953f25d2602cc1c1b5ba5cc356f290499f4))
- **catalog:** Filter and list models by hosted data location in [#3604](https://github.com/mozilla-ai/otari/pull/3604) by [@jigjigjig](https://github.com/jigjigjig) ([`8119cad`](https://github.com/mozilla-ai/otari/commit/8119cad6792a58e8735b413cd973deadc26b6d01))
- **models:** List a model's description, release date and knowledge cutoff in [#3577](https://github.com/mozilla-ai/otari/pull/3577) by [@daavoo](https://github.com/daavoo) ([`1039f33`](https://github.com/mozilla-ai/otari/commit/1039f339e4a40ad668bfc579829c695cfb623ca9))


### Maintenance

- **BREAKING:** **identity:** One place decides what an address proves in [#3595](https://github.com/mozilla-ai/otari/pull/3595) by [@peteski22](https://github.com/peteski22) ([`0bc3a10`](https://github.com/mozilla-ai/otari/commit/0bc3a10738e6991a62f481feeb6d13ede7863c72))



### New Contributors

- [@mufasil](https://github.com/mufasil) made their first contribution in [#3556](https://github.com/mozilla-ai/otari/pull/3556)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.57.1...v0.58.0
## [0.57.1](https://github.com/mozilla-ai/otari/releases/tag/v0.57.1) - 2026-11-25



### Bug Fixes

- **dashboard:** Show budget ids on the organization's Spend & budgets table in [#3588](https://github.com/mozilla-ai/otari/pull/3588) by [@jigjigjig](https://github.com/jigjigjig) ([`c435fd3`](https://github.com/mozilla-ai/otari/commit/c435fd342c2ae3257729c037c1ad65c83676906f))
- **dashboard:** Say when a trace's fallback also failed in [#3589](https://github.com/mozilla-ai/otari/pull/3589) by [@jigjigjig](https://github.com/jigjigjig) ([`cf86a9b`](https://github.com/mozilla-ai/otari/commit/cf86a9b0ad5792fd1cb2f5781dd982bcf7bb05ca))


### Security

- **identity:** Prove only the address the provider asserted in [#3590](https://github.com/mozilla-ai/otari/pull/3590) by [@peteski22](https://github.com/peteski22) ([`2c0be82`](https://github.com/mozilla-ai/otari/commit/2c0be821693253fa8d34c7b1bebf710f97fd5535))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.57.0...v0.57.1
## [0.57.0](https://github.com/mozilla-ai/otari/releases/tag/v0.57.0) - 2026-11-25



### Bug Fixes

- **usage:** Record the model name the caller sent on each usage row in [#3568](https://github.com/mozilla-ai/otari/pull/3568) by [@daavoo](https://github.com/daavoo) ([`71c3a26`](https://github.com/mozilla-ai/otari/commit/71c3a266432ede41dedd503137b93697c3736b6a))
- **keys:** Fix clipped and misaligned parts of the Create API key dialog in [#3578](https://github.com/mozilla-ai/otari/pull/3578) by [@jigjigjig](https://github.com/jigjigjig) ([`ec7c953`](https://github.com/mozilla-ai/otari/commit/ec7c953ab08e541bd0f0ab230973cafb9cf9e942))


### Features

- **routing:** Record each subagent decision by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`a2262ca`](https://github.com/mozilla-ai/otari/commit/a2262caad8a77a152e3508a788bb8190492a74af))
- **routing:** Accept a subagent's outcome and price its baseline by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`0e3fbf2`](https://github.com/mozilla-ai/otari/commit/0e3fbf2bc8b54e0f34aee408185fb9719ab0ba89))
- **otari-router:** Report each routed subagent's tokens by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`207afef`](https://github.com/mozilla-ai/otari/commit/207afefa18a4dbe2e5c9bb6fbc42b3e1bbd8f728))
- **routing:** Read what the subagent router saved by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`afa44d9`](https://github.com/mozilla-ai/otari/commit/afa44d90ed3eafa59c47d3590e040f57da403703))
- **web:** Add a router savings view to sessions by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4463315`](https://github.com/mozilla-ai/otari/commit/4463315be9f1aa3cb340fb4a38ac96bca98d9ab4))
- **web:** Show the router's saving on home in [#3545](https://github.com/mozilla-ai/otari/pull/3545) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`1e5cecc`](https://github.com/mozilla-ai/otari/commit/1e5ceccc9198cd65f7bf1306ca08cb8d907f9482))
- **inference:** Say whether the deployment paid for a completion in [#3562](https://github.com/mozilla-ai/otari/pull/3562) by [@daavoo](https://github.com/daavoo) ([`99372fe`](https://github.com/mozilla-ai/otari/commit/99372fecb45c66191fb2babeca3b596773e0f1bd))
- **web:** Let a link name the workspace a sessions view shows by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`802533d`](https://github.com/mozilla-ai/otari/commit/802533dae8e2a9df924509f67a8386f6b73f8148))
- **web:** Carry the team home workspace filter into the sessions views by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4fc2f25`](https://github.com/mozilla-ai/otari/commit/4fc2f25f90984a7bd1617b8a6c4840477a58e682))
- **identity:** Let an operator turn organization SSO off for the deployment in [#3580](https://github.com/mozilla-ai/otari/pull/3580) by [@peteski22](https://github.com/peteski22) ([`f7ddd76`](https://github.com/mozilla-ai/otari/commit/f7ddd7645ea15fd8520ed07c1dfe3169e9689770))


### Maintenance

- **BREAKING:** **mail:** Publish how far an email gets, not whether one can be sent in [#3566](https://github.com/mozilla-ai/otari/pull/3566) by [@peteski22](https://github.com/peteski22) ([`702c63a`](https://github.com/mozilla-ai/otari/commit/702c63abaa8b17e8318e35e4fd701eb4e6525f2e))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.56.1...v0.57.0
## [0.56.1](https://github.com/mozilla-ai/otari/releases/tag/v0.56.1) - 2026-11-24



### Bug Fixes

- **routing:** Stop leading with offerings that keep failing in [#3564](https://github.com/mozilla-ai/otari/pull/3564) by [@hasangzl](https://github.com/hasangzl) ([`b0c85eb`](https://github.com/mozilla-ai/otari/commit/b0c85eb3bc5ae680fe49e708a03422e1ebc4ab26))
- **tools:** Code execution takes a language and refuses the ones it cannot run in [#3549](https://github.com/mozilla-ai/otari/pull/3549) by [@aittalam](https://github.com/aittalam) ([`c3ac91d`](https://github.com/mozilla-ai/otari/commit/c3ac91dd7d20945c7d9a614de8b30cc9ed7ef51e))
- **web:** An organization key's hint names the allowance it spares, not the address in [#3565](https://github.com/mozilla-ai/otari/pull/3565) by [@aittalam](https://github.com/aittalam) ([`588a70f`](https://github.com/mozilla-ai/otari/commit/588a70f351fb653b1e91ae9cb9d534c254b8c1dd))


### Features

- **hook:** Add a native pi harness to otari hook in [#2427](https://github.com/mozilla-ai/otari/pull/2427) by [@agpituk](https://github.com/agpituk) ([`dfa2a4e`](https://github.com/mozilla-ai/otari/commit/dfa2a4e48671ecfaefd543c4038bc50f93acd26c))
- **usage:** Report which usage the deployment paid for in [#3550](https://github.com/mozilla-ai/otari/pull/3550) by [@daavoo](https://github.com/daavoo) ([`0c8b835`](https://github.com/mozilla-ai/otari/commit/0c8b8350d5f35ba49f8f36cdf89637ccae595e1c))
- **any-search:** Add Keenable, with or without an API key in [#3555](https://github.com/mozilla-ai/otari/pull/3555) by [@aittalam](https://github.com/aittalam) ([`8cbab9b`](https://github.com/mozilla-ai/otari/commit/8cbab9b9873c80398127fd221104b3a475c4e9aa))
- **providers:** Authenticate to a tenant endpoint behind an edge proxy in [#3532](https://github.com/mozilla-ai/otari/pull/3532) by [@peteski22](https://github.com/peteski22) ([`0adc7f6`](https://github.com/mozilla-ai/otari/commit/0adc7f6ac1e8b9d916578f48030f7de68c31abb4))


### Security

- **identity:** Do not treat an address claimed through a session as proved in [#3567](https://github.com/mozilla-ai/otari/pull/3567) by [@peteski22](https://github.com/peteski22) ([`783a445`](https://github.com/mozilla-ai/otari/commit/783a4454015da86c928ee2e9b7c4d43ed40017d0))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.56.0...v0.56.1
## [0.56.0](https://github.com/mozilla-ai/otari/releases/tag/v0.56.0) - 2026-11-24



### Bug Fixes

- **audio:** Measure the length of a webm upload by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4d546ce`](https://github.com/mozilla-ai/otari/commit/4d546ce7b51f7fec2b9e93907ebbe5e4c6303a32))
- **models:** List a limit another offering of the model reports in [#3529](https://github.com/mozilla-ai/otari/pull/3529) by [@tbille](https://github.com/tbille) ([`40ab013`](https://github.com/mozilla-ai/otari/commit/40ab013ebeff291560b9b7a36701b852d55759f3))
- **model-access:** Accept a model's catalog id in allowed_models in [#3531](https://github.com/mozilla-ai/otari/pull/3531) by [@tbille](https://github.com/tbille) ([`b0b138b`](https://github.com/mozilla-ai/otari/commit/b0b138bae18b8085ec1bf82749aa4cfbd308287b))
- **routing:** Log an exhausted fallback plan as a warning when every provider failed in [#3537](https://github.com/mozilla-ai/otari/pull/3537) by [@tbille](https://github.com/tbille) ([`a06a0b8`](https://github.com/mozilla-ai/otari/commit/a06a0b8710c49705c5e8b5dfc8db3087d9407f81))
- **inference:** Log a provider's failure as a warning, not an error in [#3536](https://github.com/mozilla-ai/otari/pull/3536) by [@tbille](https://github.com/tbille) ([`321c477`](https://github.com/mozilla-ai/otari/commit/321c4776bd5813b23449debe77d8b147b0dab07f))
- **tools:** Stop offering a gateway tool once its max_uses is used up in [#3543](https://github.com/mozilla-ai/otari/pull/3543) by [@aittalam](https://github.com/aittalam) ([`b0e6163`](https://github.com/mozilla-ai/otari/commit/b0e61632e7434b4e2665fa8a2b594c836912fe24))
- **models:** Describe an organization key's model under its provider in [#3544](https://github.com/mozilla-ai/otari/pull/3544) by [@daavoo](https://github.com/daavoo) ([`5de5c69`](https://github.com/mozilla-ai/otari/commit/5de5c695112bb1cf3224d4e433999df6edcc162c))
- **dashboard:** Models > providers table cleanup, action menu and borders in [#3542](https://github.com/mozilla-ai/otari/pull/3542) by [@jigjigjig](https://github.com/jigjigjig) ([`da35ea8`](https://github.com/mozilla-ai/otari/commit/da35ea8c0ef4929e75f00a972c65c75e81e867d4))
- **organizations:** Do not tell an unverified signup it can sign in in [#3539](https://github.com/mozilla-ai/otari/pull/3539) by [@peteski22](https://github.com/peteski22) ([`722a3df`](https://github.com/mozilla-ai/otari/commit/722a3dfdce2e1ce28e22e97345737444af6ba99c))
- **tools:** Stop offering Search and Fetch once web_search_max_calls is reached in [#3547](https://github.com/mozilla-ai/otari/pull/3547) by [@aittalam](https://github.com/aittalam) ([`3acdff5`](https://github.com/mozilla-ai/otari/commit/3acdff51a4501a3cad3db4cbf08109a58e8e1038))
- **hook:** Stop setup and generate following a symlink out of the repository by [@macaab26](https://github.com/macaab26) ([`d1a0909`](https://github.com/mozilla-ai/otari/commit/d1a0909860528009216b17f99673d4c15de9fc97))
- **web:** Give the deployment's budgets their own page, so Spend & budgets is always the organization's in [#3446](https://github.com/mozilla-ai/otari/pull/3446) by [@daavoo](https://github.com/daavoo) ([`f8d7e61`](https://github.com/mozilla-ai/otari/commit/f8d7e6167879cce4e65082f830f49ebf88d9e797))


### Features

- An organization key brings its own account or its own server in [#3548](https://github.com/mozilla-ai/otari/pull/3548) by [@aittalam](https://github.com/aittalam) ([`01f9295`](https://github.com/mozilla-ai/otari/commit/01f92954d1013abccf0271a865e2f016acffd4ea))
- **errors:** Give the user-mismatch 403 and the request-MCP-servers 400 a stable code in [#3444](https://github.com/mozilla-ai/otari/pull/3444) by [@daavoo](https://github.com/daavoo) ([`10b8e73`](https://github.com/mozilla-ai/otari/commit/10b8e7332d90f3fda1b1235610789090d236f787))


### Maintenance

- **BREAKING:** **invitations:** Replace correlated booleans with one next_step in [#3559](https://github.com/mozilla-ai/otari/pull/3559) by [@peteski22](https://github.com/peteski22) ([`2106295`](https://github.com/mozilla-ai/otari/commit/2106295735a517ddb356a59b28d0b7174f717677))


### Performance

- **providers:** Resolve a request's hosted providers on one read in [#3538](https://github.com/mozilla-ai/otari/pull/3538) by [@tbille](https://github.com/tbille) ([`a797672`](https://github.com/mozilla-ai/otari/commit/a797672a762f85923291aaa584df99f75303b3ed))
- **usage:** Read a summary's totals and breakdowns in one pass in [#3510](https://github.com/mozilla-ai/otari/pull/3510) by [@daavoo](https://github.com/daavoo) ([`6982f99`](https://github.com/mozilla-ai/otari/commit/6982f9998e9dd4e7d681e602bac4f889e6b27fda))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.55.1...v0.56.0
## [0.55.1](https://github.com/mozilla-ai/otari/releases/tag/v0.55.1) - 2026-11-23



### Bug Fixes

- **files:** Keep the pinned client in an org key's file sessions in [#3485](https://github.com/mozilla-ai/otari/pull/3485) by [@hitakshiA](https://github.com/hitakshiA) ([`12a65ec`](https://github.com/mozilla-ai/otari/commit/12a65eced273bdb3f044eda4f024501f3202ae1d))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.55.0...v0.55.1
## [0.55.0](https://github.com/mozilla-ai/otari/releases/tag/v0.55.0) - 2026-11-23



### Bug Fixes

- **mail:** Decide a link's kind by whether the email reaches its recipient in [#3451](https://github.com/mozilla-ai/otari/pull/3451) by [@peteski22](https://github.com/peteski22) ([`908d7e0`](https://github.com/mozilla-ai/otari/commit/908d7e048f4cf7c2dcecee8a7023ac0d7dd81a97))
- **dashboard:** Drop the byte ceiling from the password hint in [#3455](https://github.com/mozilla-ai/otari/pull/3455) by [@jigjigjig](https://github.com/jigjigjig) ([`a7e2e32`](https://github.com/mozilla-ai/otari/commit/a7e2e32ba4288afc6adb220ed0cde458b6f4eff2))
- **routing:** Say why backups were not tried after a tool loop locks in by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`e976d7d`](https://github.com/mozilla-ai/otari/commit/e976d7da07160bdf1ddacf9c38aed910003112bc))
- **tools:** Report internal_error for a search or fetch that raised in [#3448](https://github.com/mozilla-ai/otari/pull/3448) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`ed451b4`](https://github.com/mozilla-ai/otari/commit/ed451b4ece18918994e68de2317a783f314e1027))
- **routing:** Accept a catalog id as a stored policy target in [#3461](https://github.com/mozilla-ai/otari/pull/3461) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`7b2871d`](https://github.com/mozilla-ai/otari/commit/7b2871d82c7f904f857728ac3d6bfa9192528611))
- **routing:** Give the reason when every candidate rejects alike by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`f5b3c08`](https://github.com/mozilla-ai/otari/commit/f5b3c08d228a29d51af6cb181863fcc99085f6ef))
- **architecture:** Read an import cycle from what each statement waits for in [#3475](https://github.com/mozilla-ai/otari/pull/3475) by [@peteski22](https://github.com/peteski22) ([`94f243e`](https://github.com/mozilla-ai/otari/commit/94f243e19b2d59b83abe9ba52389dc54042e863f))
- **guardrails:** Report the service's http status as the unavailable reason by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`b37af1b`](https://github.com/mozilla-ai/otari/commit/b37af1bae31d933797e5e7d3306fc14d0ae617ea))
- **guardrails:** Refuse a guardrail with no service as a 424 by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`a7d581d`](https://github.com/mozilla-ai/otari/commit/a7d581d952ad9cd343fe7aeed138b1d20a8de5aa))
- **responses:** Serve a model the vendor refuses natively as chat by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`ab8c1a8`](https://github.com/mozilla-ai/otari/commit/ab8c1a818d1a373613870ea1022668d7cba1a5bd))
- **routing:** Say which candidates failed when the last one timed out in [#3471](https://github.com/mozilla-ai/otari/pull/3471) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`604c7c3`](https://github.com/mozilla-ai/otari/commit/604c7c36963482b1fc1f36bf095dc36853b8305f))


### Features

- **catalog:** List temperature in supported_parameters in [#3466](https://github.com/mozilla-ai/otari/pull/3466) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`0e9f505`](https://github.com/mozilla-ai/otari/commit/0e9f5056d312b183b966a321d8a0077a2be6e532))
- **guardrails:** Give the guardrail 502 a stable error code by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`9e727cc`](https://github.com/mozilla-ai/otari/commit/9e727cc2d0ede4b6f3a6933259c4e8d57a3d65fc))
- **guardrails:** Keep the categories a guardrail says fired by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`ba9ee54`](https://github.com/mozilla-ai/otari/commit/ba9ee54c003687a91efec743ba99db3d7a5fb71f))
- **traces:** Record what a guardrail says fired by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`b6abe6b`](https://github.com/mozilla-ai/otari/commit/b6abe6baa894a5f47447457503f49431df792ace))
- **guardrails:** Say which categories fired when a guardrail blocks by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`603a88c`](https://github.com/mozilla-ai/otari/commit/603a88c2d931c93df07632779904a7ba1d107cab))


### Maintenance

- **BREAKING:** **identity:** Record that an address was proved, not that it was not in [#3482](https://github.com/mozilla-ai/otari/pull/3482) by [@peteski22](https://github.com/peteski22) ([`449813d`](https://github.com/mozilla-ai/otari/commit/449813dd54439fd0e4387e9b9d3f186c35cd876a))


### Other

- Update zdr.md by [@ssaantunes](https://github.com/ssaantunes) ([`a8d2960`](https://github.com/mozilla-ai/otari/commit/a8d2960dff14b31272c34007f761b8d698e2062d))
- Update SUMMARY.md by [@ssaantunes](https://github.com/ssaantunes) ([`8970745`](https://github.com/mozilla-ai/otari/commit/897074587c812cb8c9f2414432e70747f458269f))


### Performance

- **hook:** Parse transcript lines with one reused json decoder in [#3472](https://github.com/mozilla-ai/otari/pull/3472) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`3d441cc`](https://github.com/mozilla-ai/otari/commit/3d441cc5172ec0f52a086c7c0e91dbe7e32edee7))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.54.0...v0.55.0
## [0.54.0](https://github.com/mozilla-ai/otari/releases/tag/v0.54.0) - 2026-11-19



### Bug Fixes

- **web:** Move old /#/ links in a module, not an inline script in [#3424](https://github.com/mozilla-ai/otari/pull/3424) by [@hasangzl](https://github.com/hasangzl) ([`ffa592b`](https://github.com/mozilla-ai/otari/commit/ffa592b3e3d237ab6e7e7a855b9e735c777201d9))
- **deps:** Lock ibm-watsonx-ai 1.9.1, which imports on Python 3.14 in [#3432](https://github.com/mozilla-ai/otari/pull/3432) by [@tbille](https://github.com/tbille) ([`fbb2d63`](https://github.com/mozilla-ai/otari/commit/fbb2d6365daab8e3453ebc74f063c8f1c8ee7b98))
- **cors:** Let a page send any request header to the inference endpoints in [#3430](https://github.com/mozilla-ai/otari/pull/3430) by [@daavoo](https://github.com/daavoo) ([`79828c0`](https://github.com/mozilla-ai/otari/commit/79828c0302590c78550bf072424af70312b03e9d))
- **home:** Show each model once, by name, in Where it went in [#3414](https://github.com/mozilla-ai/otari/pull/3414) by [@jigjigjig](https://github.com/jigjigjig) ([`0e6fa5b`](https://github.com/mozilla-ai/otari/commit/0e6fa5bcf0c2c2b1fda78cf2ae5cac2c38fadfd4))
- **home:** Name the top model on one line in [#3419](https://github.com/mozilla-ai/otari/pull/3419) by [@jigjigjig](https://github.com/jigjigjig) ([`d0a115a`](https://github.com/mozilla-ai/otari/commit/d0a115af2dfee14a210176e8a2898d5ace3a79ce))
- **hosted-providers:** Rebuild the catalog selector index after a hosted write in [#3395](https://github.com/mozilla-ai/otari/pull/3395) by [@daavoo](https://github.com/daavoo) ([`79af8bd`](https://github.com/mozilla-ai/otari/commit/79af8bd555ffe7a745af03cafb99afbda069006c))
- **mail:** Refuse an email address with a non-ASCII local part in [#3295](https://github.com/mozilla-ai/otari/pull/3295) by [@tomron](https://github.com/tomron) ([`fb8e971`](https://github.com/mozilla-ai/otari/commit/fb8e971bb632d2cd45945e4a52dc2fcaeec76e55))
- **responses:** Always send cache_write_tokens in a Responses usage in [#3435](https://github.com/mozilla-ai/otari/pull/3435) by [@daavoo](https://github.com/daavoo) ([`03efbf2`](https://github.com/mozilla-ai/otari/commit/03efbf2dc68012be403da4c47c8234f2f1b3bfdb))
- **usage:** Bill the cache writes a Responses usage reports in [#3436](https://github.com/mozilla-ai/otari/pull/3436) by [@daavoo](https://github.com/daavoo) ([`a540b31`](https://github.com/mozilla-ai/otari/commit/a540b317b843b966cfcebec98a2909113445a13a))
- **any-search,any-fetch:** Follow no redirect from a provider's API, and fail on a 3xx answer in [#3416](https://github.com/mozilla-ai/otari/pull/3416) by [@aittalam](https://github.com/aittalam) ([`1dc9506`](https://github.com/mozilla-ai/otari/commit/1dc9506f23042a7f5061eadbd935eabbb7fdd8a4))
- **oauth-apps:** Admit an open app only by the origin a browser writes in [#3433](https://github.com/mozilla-ai/otari/pull/3433) by [@daavoo](https://github.com/daavoo) ([`be80e94`](https://github.com/mozilla-ai/otari/commit/be80e94cc7e4905cbd3047c62500bcc9bad1203c))
- **usage:** Keep a single round's cache-write breakdown in the Responses tool loop in [#3431](https://github.com/mozilla-ai/otari/pull/3431) by [@daavoo](https://github.com/daavoo) ([`ee99ed5`](https://github.com/mozilla-ai/otari/commit/ee99ed5fc47ff63332c213522f861cb6df479250))
- **telemetry:** Refuse agent telemetry admitted before its user's erasure in [#3438](https://github.com/mozilla-ai/otari/pull/3438) by [@daavoo](https://github.com/daavoo) ([`e17ee40`](https://github.com/mozilla-ai/otari/commit/e17ee4024404808849e15fa234b3c8ab66256ffb))
- **tools:** Name the workspace switch in tool refusals and tool rows in [#3418](https://github.com/mozilla-ai/otari/pull/3418) by [@aittalam](https://github.com/aittalam) ([`687b00c`](https://github.com/mozilla-ai/otari/commit/687b00c415afafce7c1fad52f859f19af55d1f62))
- **models:** Name routing policies in the unknown-model error in [#3420](https://github.com/mozilla-ai/otari/pull/3420) by [@aittalam](https://github.com/aittalam) ([`0d272aa`](https://github.com/mozilla-ai/otari/commit/0d272aae95672d003ee36425dd5dfce6eccca77e))
- **catalog:** Resolve a bare name whose version Claude Code writes with a dash in [#3439](https://github.com/mozilla-ai/otari/pull/3439) by [@daavoo](https://github.com/daavoo) ([`df23449`](https://github.com/mozilla-ai/otari/commit/df23449b3f9f5115d603a6e344838d3c7af65705))
- **messages:** Serve OpenAI's own API through the Responses bridge by default in [#3440](https://github.com/mozilla-ai/otari/pull/3440) by [@daavoo](https://github.com/daavoo) ([`840920d`](https://github.com/mozilla-ai/otari/commit/840920dea23daeccc62d72b1312ea9b509d9829a))
- **usage:** Read a bridged provider's Responses usage leniently in the tool loop in [#3445](https://github.com/mozilla-ai/otari/pull/3445) by [@daavoo](https://github.com/daavoo) ([`bc35d58`](https://github.com/mozilla-ai/otari/commit/bc35d5862f6d6e5bd803bcedb39e30b7f9a672cc))


### Features

- **oauth-apps:** Let unregistered sites connect, with a key limit and expiry in [#3422](https://github.com/mozilla-ai/otari/pull/3422) by [@daavoo](https://github.com/daavoo) ([`1c75c78`](https://github.com/mozilla-ai/otari/commit/1c75c780c1cdd143c8ad3e217141d668873bd1f0))
- **architecture:** Check that no baseline gives back room in [#3410](https://github.com/mozilla-ai/otari/pull/3410) by [@peteski22](https://github.com/peteski22) ([`239f959`](https://github.com/mozilla-ai/otari/commit/239f959551f2f0cb387d8f9bec7d3a6d7eba3cbe))
- **BREAKING:** **organizations:** Accept and decline an invitation in [#3409](https://github.com/mozilla-ai/otari/pull/3409) by [@peteski22](https://github.com/peteski22) ([`1c7a9df`](https://github.com/mozilla-ai/otari/commit/1c7a9dfc8593931f333df0e1b72c473676917515))
- **ports:** Add the account country port by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`be40fff`](https://github.com/mozilla-ai/otari/commit/be40fff33c48b46193829161d22fc49b67865443))
- **providers:** Check the account's country in the provider country gate by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2709202`](https://github.com/mozilla-ai/otari/commit/2709202c6a0225d480ac504ae66f6e837d4bc14b))
- **catalog:** Show each provider's latency and throughput on the model page in [#3393](https://github.com/mozilla-ai/otari/pull/3393) by [@daavoo](https://github.com/daavoo) ([`c0510b4`](https://github.com/mozilla-ai/otari/commit/c0510b4dbba8da200aa5251f802e8b34a64b0cb5))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.53.0...v0.54.0
## [0.53.0](https://github.com/mozilla-ai/otari/releases/tag/v0.53.0) - 2026-11-18



### Bug Fixes

- **provider-keys:** Hold an organization key's api_base to public addresses by [@tbille](https://github.com/tbille) ([`60d3640`](https://github.com/mozilla-ai/otari/commit/60d3640af88695977c823ba727601cda30cffa91))


### Security

- Hold MCP and guardrail destinations to public addresses by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`3ff5e44`](https://github.com/mozilla-ai/otari/commit/3ff5e4444d1cebaaddf63299e1815cb58c78e3b5))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.52.0...v0.53.0
## [0.52.0](https://github.com/mozilla-ai/otari/releases/tag/v0.52.0) - 2026-11-18



### Bug Fixes

- **demo:** Call the API under /api/v1 in [#3383](https://github.com/mozilla-ai/otari/pull/3383) by [@daavoo](https://github.com/daavoo) ([`9da9479`](https://github.com/mozilla-ai/otari/commit/9da94790e388650848fc7d617a3bcceb546be16e))
- **budgets:** Hold an output limit for each of a chat request's n choices in [#3385](https://github.com/mozilla-ai/otari/pull/3385) by [@daavoo](https://github.com/daavoo) ([`eaa926d`](https://github.com/mozilla-ai/otari/commit/eaa926d2f0fcbcf4b9bccad794b8d467f090c317))
- **routing:** Leave reasoning off a non-reasoning fallback on Responses and Messages in [#3065](https://github.com/mozilla-ai/otari/pull/3065) by [@Vidhaankhare16](https://github.com/Vidhaankhare16) ([`ab9e935`](https://github.com/mozilla-ai/otari/commit/ab9e935bf504bf3c57c4c8d22f138384577e503c))
- **marks:** Stop gating any-llm providers on a mark in [#3413](https://github.com/mozilla-ai/otari/pull/3413) by [@jigjigjig](https://github.com/jigjigjig) ([`9990e9e`](https://github.com/mozilla-ai/otari/commit/9990e9eec2edff5b816bc878f0b26ce9f77358f5))


### Features

- **tools:** Say whether direct search and fetch would run for the caller in [#3366](https://github.com/mozilla-ai/otari/pull/3366) by [@daavoo](https://github.com/daavoo) ([`1a9510e`](https://github.com/mozilla-ai/otari/commit/1a9510e1511a136c1fee0988e118341125b30774))
- **traces:** Show a session client's language and its SDK version in [#3389](https://github.com/mozilla-ai/otari/pull/3389) by [@tbille](https://github.com/tbille) ([`8450eb0`](https://github.com/mozilla-ai/otari/commit/8450eb0896b7463579d2c0438f379559d034bad1))
- **keys:** Give new keys the tool and MCP scopes by default in [#3397](https://github.com/mozilla-ai/otari/pull/3397) by [@daavoo](https://github.com/daavoo) ([`5a30d2f`](https://github.com/mozilla-ai/otari/commit/5a30d2fd1c6307f3aafcc5842f3575a8941f4e8d))
- **playground:** Offer web fetch in the Playground's tools menu in [#3392](https://github.com/mozilla-ai/otari/pull/3392) by [@aittalam](https://github.com/aittalam) ([`d6e2b0f`](https://github.com/mozilla-ai/otari/commit/d6e2b0f34e8e724e75bd0d3035fcbc34d20a4974))
- **architecture:** Cap how many definitions the composition root holds in [#3386](https://github.com/mozilla-ai/otari/pull/3386) by [@peteski22](https://github.com/peteski22) ([`3599c97`](https://github.com/mozilla-ai/otari/commit/3599c9713c641441b5c7f25458454de9716ef0b9))
- Add You.com to any-search and any-fetch in [#3064](https://github.com/mozilla-ai/otari/pull/3064) by [@itsakhilyou](https://github.com/itsakhilyou) ([`f198519`](https://github.com/mozilla-ai/otari/commit/f1985190950220bb4d222c4ca30b444b73d709f4))
- **marks:** Draw the model makers the hosted catalog lists in [#3406](https://github.com/mozilla-ai/otari/pull/3406) by [@jigjigjig](https://github.com/jigjigjig) ([`c803957`](https://github.com/mozilla-ai/otari/commit/c803957bfec0c3fe09ad7334af24a9388e987dae))
- **hosted-providers:** Serve one provider from several regions in [#3403](https://github.com/mozilla-ai/otari/pull/3403) by [@tbille](https://github.com/tbille) ([`b5e6b18`](https://github.com/mozilla-ai/otari/commit/b5e6b18545613bb70c5f35e3e57d3f6f8026f79f))
- **home:** Break spend down by provider in [#3415](https://github.com/mozilla-ai/otari/pull/3415) by [@jigjigjig](https://github.com/jigjigjig) ([`26c0ee3`](https://github.com/mozilla-ai/otari/commit/26c0ee39eb19c7d2f36870d473cbc226d69784d7))
- **home:** Pick spend windows Today, Yesterday, 7D, 30D, 3M and 6M in [#3417](https://github.com/mozilla-ai/otari/pull/3417) by [@jigjigjig](https://github.com/jigjigjig) ([`9a1aba6`](https://github.com/mozilla-ai/otari/commit/9a1aba65bec6e468fe4cf45e5a8d5b947927666f))


### Other

- Update zdr.md by [@ssaantunes](https://github.com/ssaantunes) ([`8b6d8e3`](https://github.com/mozilla-ai/otari/commit/8b6d8e3f1d7bd9ee0921f6da7d24ee27b71eae8f))


### Performance

- **tools:** Cache which workspaces attach an MCP server to every request in [#3398](https://github.com/mozilla-ai/otari/pull/3398) by [@daavoo](https://github.com/daavoo) ([`ed83319`](https://github.com/mozilla-ai/otari/commit/ed833191942e50c0029ebfdcde5ab710217fcb96))



### New Contributors

- [@itsakhilyou](https://github.com/itsakhilyou) made their first contribution in [#3064](https://github.com/mozilla-ai/otari/pull/3064)
- [@thbabs](https://github.com/thbabs) made their first contribution in [#2525](https://github.com/mozilla-ai/otari/pull/2525)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.51.0...v0.52.0
## [0.51.0](https://github.com/mozilla-ai/otari/releases/tag/v0.51.0) - 2026-11-18



### Features

- **web:** Reorganize the dashboard around Home, Sessions, People and Rules in [#3375](https://github.com/mozilla-ai/otari/pull/3375) by [@jigjigjig](https://github.com/jigjigjig) ([`a4455ab`](https://github.com/mozilla-ai/otari/commit/a4455abdfb3448a5c9914c07238a5a152c1950a4))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.50.0...v0.51.0
## [0.50.0](https://github.com/mozilla-ai/otari/releases/tag/v0.50.0) - 2026-11-18



### Bug Fixes

- **mcp:** Make sign-in links single-use in [#3356](https://github.com/mozilla-ai/otari/pull/3356) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`159c1b1`](https://github.com/mozilla-ai/otari/commit/159c1b14f5add3d780eb819a264e79560b137a3d))
- **oauth-apps:** Name public_base_url's origin as the issuer behind a proxy by [@daavoo](https://github.com/daavoo) ([`f464620`](https://github.com/mozilla-ai/otari/commit/f46462070c9f122e51264b6e5f86c64887cb2bbb))


### Features

- **web:** Fold the less common key scopes under Advanced scopes in [#3358](https://github.com/mozilla-ai/otari/pull/3358) by [@hasangzl](https://github.com/hasangzl) ([`12be23b`](https://github.com/mozilla-ai/otari/commit/12be23b15a2bfc233d98ec5ab4718a249078e2a2))
- **architecture:** Cap the imports that reach below a non-domain service package by [@peteski22](https://github.com/peteski22) ([`1cac7cd`](https://github.com/mozilla-ai/otari/commit/1cac7cdde5101ee78db46ef107a81db94611d32c))
- **traces:** Group opencode requests into sessions by its own header in [#3345](https://github.com/mozilla-ai/otari/pull/3345) by [@omelhus](https://github.com/omelhus) ([`df6676c`](https://github.com/mozilla-ai/otari/commit/df6676c34d1969379155a7ea5cc5dd8150a1d24d))
- **onboarding:** Carry the first-run sheet into its payoff with a wave in [#3368](https://github.com/mozilla-ai/otari/pull/3368) by [@jigjigjig](https://github.com/jigjigjig) ([`535e7fe`](https://github.com/mozilla-ai/otari/commit/535e7feba4afcfe0682f3d682f1fcb2c5d5d209e))
- **traces:** Group more agent harnesses' requests into sessions by their own headers in [#3370](https://github.com/mozilla-ai/otari/pull/3370) by [@tbille](https://github.com/tbille) ([`62271af`](https://github.com/mozilla-ai/otari/commit/62271af696017c0a4171e32d3d0e6a275c99f85f))
- **web:** Show each recognized harness's logo on its session in [#3371](https://github.com/mozilla-ai/otari/pull/3371) by [@tbille](https://github.com/tbille) ([`5747c52`](https://github.com/mozilla-ai/otari/commit/5747c524bcbabfac2a33f8a1e939633b0673b391))
- **hosted-providers:** A page per provider, with models grouped by vendor, a vendor switch and a price resync in [#3367](https://github.com/mozilla-ai/otari/pull/3367) by [@tbille](https://github.com/tbille) ([`16bc561`](https://github.com/mozilla-ai/otari/commit/16bc56141c935b1867980c37c6ee1f5855990d4c))
- **onboarding:** Offer the setup key already issued when the guide is reopened in [#3373](https://github.com/mozilla-ai/otari/pull/3373) by [@tbille](https://github.com/tbille) ([`34f60d6`](https://github.com/mozilla-ai/otari/commit/34f60d66bbf9701693d931e1fbf5d297ada52221))
- **web:** Give every dashboard page its own path instead of a /#/ address in [#3372](https://github.com/mozilla-ai/otari/pull/3372) by [@tbille](https://github.com/tbille) ([`3289c5a`](https://github.com/mozilla-ai/otari/commit/3289c5ab6192061f420be258c7f1779a3e1e6f10))
- **traces:** Recognize more agent harnesses and draw their logos in [#3380](https://github.com/mozilla-ai/otari/pull/3380) by [@tbille](https://github.com/tbille) ([`31765e3`](https://github.com/mozilla-ai/otari/commit/31765e3bf4aa3e672df88a9f6b8840d5e3b9cb6b))



### New Contributors

- [@omelhus](https://github.com/omelhus) made their first contribution in [#3345](https://github.com/mozilla-ai/otari/pull/3345)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.49.0...v0.50.0
## [0.49.0](https://github.com/mozilla-ai/otari/releases/tag/v0.49.0) - 2026-11-17



### Bug Fixes

- **budgets:** Hold each tool-loop round's reported output before the next round in [#3318](https://github.com/mozilla-ai/otari/pull/3318) by [@daavoo](https://github.com/daavoo) ([`31a7d88`](https://github.com/mozilla-ai/otari/commit/31a7d888d892b03ccbfcda24adb3ef7e00ce776d))
- **billing:** Price a tool whose name is past the meter cap under its full name by [@BruceWayne733](https://github.com/BruceWayne733) ([`83ce0a8`](https://github.com/mozilla-ai/otari/commit/83ce0a81e304d61bc11a9f7c6c20035fe2877d07))
- **files:** Treat a malformed storage ref like any other store failure in [#3180](https://github.com/mozilla-ai/otari/pull/3180) by [@0xvikram](https://github.com/0xvikram) ([`50f8220`](https://github.com/mozilla-ai/otari/commit/50f822025ef97591682cc6acfc3a0e6795a57e75))
- **health:** Log a database outage once, not on every readiness probe in [#3179](https://github.com/mozilla-ai/otari/pull/3179) by [@0xvikram](https://github.com/0xvikram) ([`f8c22be`](https://github.com/mozilla-ai/otari/commit/f8c22bed5570a17116b93947ab31d3422c3416e4))
- **lifespan:** Keep a failing cache reset from aborting shutdown in [#3178](https://github.com/mozilla-ai/otari/pull/3178) by [@0xvikram](https://github.com/0xvikram) ([`81089fc`](https://github.com/mozilla-ai/otari/commit/81089fcde2e9794336d9836b1a6016a1f6b56743))
- **batches:** Log per-result usage and redact item errors in [#3250](https://github.com/mozilla-ai/otari/pull/3250) by [@mikemikimike](https://github.com/mikemikimike) ([`511b4a4`](https://github.com/mozilla-ai/otari/commit/511b4a403eb60cd9653fc63e262b6361d5fd7efd))
- **tools:** Refuse a gateway tool call whose arguments are not a JSON… in [#3177](https://github.com/mozilla-ai/otari/pull/3177) by [@0xvikram](https://github.com/0xvikram) ([`31c7959`](https://github.com/mozilla-ai/otari/commit/31c7959290e1e2d462121c3b0b553e90dd194a7b))
- **api:** Restore the dependency names a second __all__ dropped in [#3331](https://github.com/mozilla-ai/otari/pull/3331) by [@peteski22](https://github.com/peteski22) ([`3741560`](https://github.com/mozilla-ai/otari/commit/3741560393a59db985f818eb096cf7837be2adf1))
- **tools:** End the last tool round as the answer even when the model calls a tool in [#3313](https://github.com/mozilla-ai/otari/pull/3313) by [@daavoo](https://github.com/daavoo) ([`f55265c`](https://github.com/mozilla-ai/otari/commit/f55265c30e7d765285b35c62d0b4afca70162357))
- **tools:** Run a request that declares only web fetch on the libraries in [#3334](https://github.com/mozilla-ai/otari/pull/3334) by [@aittalam](https://github.com/aittalam) ([`c7f2cb6`](https://github.com/mozilla-ai/otari/commit/c7f2cb670c044cdc9b084247244183d10c9c89c4))
- **usage:** Leave the calling key's own user unlabeled on the key usage routes in [#3347](https://github.com/mozilla-ai/otari/pull/3347) by [@daavoo](https://github.com/daavoo) ([`386e762`](https://github.com/mozilla-ai/otari/commit/386e762e863e09315009c6df7cc1794ee8d7249a))
- **routing:** Accept an organization key's request prefix as a policy or alias target in [#3343](https://github.com/mozilla-ai/otari/pull/3343) by [@daavoo](https://github.com/daavoo) ([`87d7877`](https://github.com/mozilla-ai/otari/commit/87d78770e4b86a38fed53df278e6a353a451fe7d))
- **usage:** Bill the answered rounds of a tool loop that later fails in [#3235](https://github.com/mozilla-ai/otari/pull/3235) by [@hitakshiA](https://github.com/hitakshiA) ([`577e195`](https://github.com/mozilla-ai/otari/commit/577e195e7ed7d0b432eb8571cfa23333be2ed1eb))
- **mcp:** Small follow-ups from the MCP governance review in [#3354](https://github.com/mozilla-ai/otari/pull/3354) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`e3de291`](https://github.com/mozilla-ai/otari/commit/e3de2913450683e2f899e7374596053884ba81bc))
- **cli:** Read the config file path from OTARI_CONFIG_PATH in [#3351](https://github.com/mozilla-ai/otari/pull/3351) by [@daavoo](https://github.com/daavoo) ([`4a6e4a2`](https://github.com/mozilla-ai/otari/commit/4a6e4a2d002c6c7ecf3b77b8b0a4cf8c551df85e))


### Features

- **architecture:** Fail an import cycle the interpreter would refuse in [#3325](https://github.com/mozilla-ai/otari/pull/3325) by [@peteski22](https://github.com/peteski22) ([`83fba4d`](https://github.com/mozilla-ai/otari/commit/83fba4d4c1e8979757d5e88ec08060e4eb4091ef))
- **architecture:** Refuse a class with behavior in the composition root in [#3340](https://github.com/mozilla-ai/otari/pull/3340) by [@peteski22](https://github.com/peteski22) ([`b516a7b`](https://github.com/mozilla-ai/otari/commit/b516a7bcad58a112f09646f3f11f7739fe4e6cb7))
- **mcp:** Add the MCP server catalog in [#3267](https://github.com/mozilla-ai/otari/pull/3267) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`178ceea`](https://github.com/mozilla-ai/otari/commit/178ceeac2d7cdbd6526116c46d28c73deed42b95))
- **mcp:** MCP server sign-in, health and member requests in [#3268](https://github.com/mozilla-ai/otari/pull/3268) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`115d7fe`](https://github.com/mozilla-ai/otari/commit/115d7fe5ff307a52ef5a07291e5804b55d25dc22))
- **web:** MCP servers page with catalog, sign-in, requests in [#3269](https://github.com/mozilla-ai/otari/pull/3269) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`cb834df`](https://github.com/mozilla-ai/otari/commit/cb834df8c9a6445cf9227aba5604833e65595f56))
- **identity:** Let a person delete their own account in [#3320](https://github.com/mozilla-ai/otari/pull/3320) by [@daavoo](https://github.com/daavoo) ([`d9a90f0`](https://github.com/mozilla-ai/otari/commit/d9a90f00ce62b699c5298d5ede5bd021657282dd))
- Link refused requests to billing and name misspelled models in [#3326](https://github.com/mozilla-ai/otari/pull/3326) by [@tbille](https://github.com/tbille) ([`bf2363d`](https://github.com/mozilla-ai/otari/commit/bf2363dc7b673f43ef8f55afd36dad06cffc7441))
- **mcp:** Say which keys can use a workspace's MCP servers in [#3352](https://github.com/mozilla-ai/otari/pull/3352) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`b1f5745`](https://github.com/mozilla-ai/otari/commit/b1f57459c44acb872ce9a4bebf315b0abe75e8b2))
- **cors:** Let browser apps exchange OAuth app tokens and call web tools with their key in [#3359](https://github.com/mozilla-ai/otari/pull/3359) by [@daavoo](https://github.com/daavoo) ([`68aac2e`](https://github.com/mozilla-ai/otari/commit/68aac2e721e3c4dd29d3cae3e203075d78315f4d))
- **admin:** Hand over the bootstrap operator role in [#3353](https://github.com/mozilla-ai/otari/pull/3353) by [@tbille](https://github.com/tbille) ([`6890b4d`](https://github.com/mozilla-ai/otari/commit/6890b4d96709d06d12d2dea66d0930ea57b69816))
- Public Providers page with each provider's terms and privacy links in [#3357](https://github.com/mozilla-ai/otari/pull/3357) by [@tbille](https://github.com/tbille) ([`3725f96`](https://github.com/mozilla-ai/otari/commit/3725f96fbf75df78434f6cfe6b312792d5555312))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.48.0...v0.49.0
## [0.48.0](https://github.com/mozilla-ai/otari/releases/tag/v0.48.0) - 2026-11-16



### Bug Fixes

- **dashboard:** Address review on the welcome dialog in [#3278](https://github.com/mozilla-ai/otari/pull/3278) by [@tbille](https://github.com/tbille) ([`5c66b7b`](https://github.com/mozilla-ai/otari/commit/5c66b7b78c542f65a01f33f09763290b0971f63c))
- **BREAKING:** **core:** Accept only a plain address as an email address in [#3286](https://github.com/mozilla-ai/otari/pull/3286) by [@peteski22](https://github.com/peteski22) ([`92c1f7d`](https://github.com/mozilla-ai/otari/commit/92c1f7d9c7551f050cd392db01047cf06c047176))
- **cors:** Refuse a wildcard host or an empty port in cors_inference_origins in [#3247](https://github.com/mozilla-ai/otari/pull/3247) by [@claude[bot]](https://github.com/claude[bot]) ([`83abefc`](https://github.com/mozilla-ai/otari/commit/83abefcfa9b7628209793c912696152df9f0ef08))
- **oauth-apps:** Keep an unregistered client_id out of the token refusal log in [#3249](https://github.com/mozilla-ai/otari/pull/3249) by [@claude[bot]](https://github.com/claude[bot]) ([`345cbe5`](https://github.com/mozilla-ai/otari/commit/345cbe500666ad392880811133cca6290dc0b135))
- Run a forced tool once, then let the model answer in [#3172](https://github.com/mozilla-ai/otari/pull/3172) by [@daavoo](https://github.com/daavoo) ([`2561956`](https://github.com/mozilla-ai/otari/commit/2561956219b99d61d8489951f53020f27ca80ecf))
- **web:** Open mobile nav drawer on swipe right from left edge in [#3294](https://github.com/mozilla-ai/otari/pull/3294) by [@annm262002](https://github.com/annm262002) ([`7d79f39`](https://github.com/mozilla-ai/otari/commit/7d79f39fb0eeef7710532523ab4181ace9f35458))
- **dashboard:** Move the sign-up terms checkbox to the foot of the card in [#3240](https://github.com/mozilla-ai/otari/pull/3240) by [@hasangzl](https://github.com/hasangzl) ([`c84f3f9`](https://github.com/mozilla-ai/otari/commit/c84f3f9116c431cc1df1340f367f54f10b69cf86))
- **dashboard:** Say when a key's end-user cap could not be read, with a retry in [#3309](https://github.com/mozilla-ai/otari/pull/3309) by [@daavoo](https://github.com/daavoo) ([`99f01b9`](https://github.com/mozilla-ai/otari/commit/99f01b9e983275e5b4cd6f1253cc1a249f2e2e76))
- **auth:** Answer a non-ASCII API key with 401, not 500 by [@tbille](https://github.com/tbille) ([`e8a8783`](https://github.com/mozilla-ai/otari/commit/e8a878326435472c78d6e64ca5f7687f19d4ef02))
- **migrations:** Chain the invitation revision onto the search key revision in [#3317](https://github.com/mozilla-ai/otari/pull/3317) by [@peteski22](https://github.com/peteski22) ([`6697266`](https://github.com/mozilla-ai/otari/commit/669726625d9b8395b774a3b7b7ca5a8182835437))
- **budgets:** Hold each tool-loop round before it is sent in [#3243](https://github.com/mozilla-ai/otari/pull/3243) by [@hitakshiA](https://github.com/hitakshiA) ([`9c35549`](https://github.com/mozilla-ai/otari/commit/9c35549630152f432ce5586d996490ccb3d38178))


### Features

- **dashboard:** Welcome a self-hosted operator with an otari.ai offer by [@tbille](https://github.com/tbille) ([`dd14d06`](https://github.com/mozilla-ai/otari/commit/dd14d06ed680efcca3e7b748ae9597bbd026d68a))
- **organizations:** Send due invitation emails and retry a failed send in [#3287](https://github.com/mozilla-ai/otari/pull/3287) by [@peteski22](https://github.com/peteski22) ([`35d59c1`](https://github.com/mozilla-ai/otari/commit/35d59c16a227bacf5360c06483df14c5b2a4ca02))
- **catalog:** Resolve a model's bare name as its one catalog id in [#3288](https://github.com/mozilla-ai/otari/pull/3288) by [@daavoo](https://github.com/daavoo) ([`a6bde64`](https://github.com/mozilla-ai/otari/commit/a6bde644d8b7431d59c3519b84bb9d79a711448a))
- **decisions:** Add Gemini as a decision provider in [#3193](https://github.com/mozilla-ai/otari/pull/3193) by [@daavoo](https://github.com/daavoo) ([`f8bd36f`](https://github.com/mozilla-ai/otari/commit/f8bd36fd3abb67206172f4d3444c0506b0ba7e45))
- **BREAKING:** **files:** Let a service key own files as its end users, and refuse unreachable file ids by [@daavoo](https://github.com/daavoo) ([`3d709c8`](https://github.com/mozilla-ai/otari/commit/3d709c8735fde2305ef8a361acfd65ced4098a17))
- **BREAKING:** **files:** Remove file_understanding_enabled in [#3310](https://github.com/mozilla-ai/otari/pull/3310) by [@daavoo](https://github.com/daavoo) ([`f411860`](https://github.com/mozilla-ai/otari/commit/f411860266b2709bc8bf5ee2e1e64de7a7ea33b0))
- **end-users:** Let a service key read its end users against its cap by [@daavoo](https://github.com/daavoo) ([`b4df1b2`](https://github.com/mozilla-ai/otari/commit/b4df1b20b1f03c6c622659855e5218c00a8455c9))
- **dashboard:** Show a service key's end users against its cap by [@daavoo](https://github.com/daavoo) ([`3c3ac42`](https://github.com/mozilla-ai/otari/commit/3c3ac4298a81937b09d72fe503c8d85591e07321))
- **BREAKING:** **keys:** Scope API keys to the endpoints they may call in [#3191](https://github.com/mozilla-ai/otari/pull/3191) by [@agpituk](https://github.com/agpituk) ([`e25a8f5`](https://github.com/mozilla-ai/otari/commit/e25a8f5a1d3de6823b1c77585b05a7ffd066a23f))
- **any-search:** Add the Brave adapter in [#3308](https://github.com/mozilla-ai/otari/pull/3308) by [@aittalam](https://github.com/aittalam) ([`286b9a7`](https://github.com/mozilla-ai/otari/commit/286b9a7742709284bd5a5b774a1bd32c0e188962))
- **BREAKING:** **any-search:** Add the Tavily adapter in [#3316](https://github.com/mozilla-ai/otari/pull/3316) by [@aittalam](https://github.com/aittalam) ([`865be42`](https://github.com/mozilla-ai/otari/commit/865be423a753528ebbed9ff00e54533b0854fde6))
- **organizations:** Create, list, cancel and resend invitations in [#3297](https://github.com/mozilla-ai/otari/pull/3297) by [@peteski22](https://github.com/peteski22) ([`0e248ea`](https://github.com/mozilla-ai/otari/commit/0e248ea190502565b561eff7600e9e6e71199a76))


### Performance

- **pricing:** Share unchanged entries, rates and strings across models.dev snapshots in [#3306](https://github.com/mozilla-ai/otari/pull/3306) by [@daavoo](https://github.com/daavoo) ([`1a44c4d`](https://github.com/mozilla-ai/otari/commit/1a44c4d40370b449828df71678766cf2426a8f29))



### New Contributors

- [@annm262002](https://github.com/annm262002) made their first contribution in [#3294](https://github.com/mozilla-ai/otari/pull/3294)
- [@Tejasv-Singh](https://github.com/Tejasv-Singh) made their first contribution in [#3296](https://github.com/mozilla-ai/otari/pull/3296)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.47.0...v0.48.0
## [0.47.0](https://github.com/mozilla-ai/otari/releases/tag/v0.47.0) - 2026-11-13



### Bug Fixes

- **identity:** Keep each sign-in's browser token in a cookie of its own in [#3225](https://github.com/mozilla-ai/otari/pull/3225) by [@peteski22](https://github.com/peteski22) ([`9e906a1`](https://github.com/mozilla-ai/otari/commit/9e906a1f8d4a37ec6c91495f56d043a1195ef4e9))
- **dashboard:** Make a service key's budget for each end user the first choice in [#3229](https://github.com/mozilla-ai/otari/pull/3229) by [@daavoo](https://github.com/daavoo) ([`b50a9dd`](https://github.com/mozilla-ai/otari/commit/b50a9dd51f6dec778ec9f4023f6392313bb536a3))
- **organizations:** Accept an email domain claim regardless of whether another organization has proved it in [#3230](https://github.com/mozilla-ai/otari/pull/3230) by [@peteski22](https://github.com/peteski22) ([`6f1fd7a`](https://github.com/mozilla-ai/otari/commit/6f1fd7a438a75e4ebaefaf0e8f0ffa1f0e092f8d))
- **usage:** Bill a stream for all the output it sent by [@hitakshiA](https://github.com/hitakshiA) ([`21bafd4`](https://github.com/mozilla-ai/otari/commit/21bafd499d6a67d48759c789e87cd4749bc0203a))
- **usage:** Keep the usage chunk off a stream that turned it off in [#3237](https://github.com/mozilla-ai/otari/pull/3237) by [@hitakshiA](https://github.com/hitakshiA) ([`e2363e3`](https://github.com/mozilla-ai/otari/commit/e2363e3bd0451d3f0d76bc26f8fec18351b41bc1))
- **dashboard:** Give the otari-ai provider the Otari mark in [#3251](https://github.com/mozilla-ai/otari/pull/3251) by [@tbille](https://github.com/tbille) ([`77cd208`](https://github.com/mozilla-ai/otari/commit/77cd20822241bb66e4b7863ac68a4ae46578cb86))
- **catalog:** Ask any-llm which models take response_format in [#3252](https://github.com/mozilla-ai/otari/pull/3252) by [@tbille](https://github.com/tbille) ([`4a0bd3f`](https://github.com/mozilla-ai/otari/commit/4a0bd3f2e315602b8577e3da7031ffe30ae3765a))
- **tools:** Decide what the search tool catalog shows in its service, by the key's allowed_tools, a page at a time by [@tbille](https://github.com/tbille) ([`02b1d22`](https://github.com/mozilla-ai/otari/commit/02b1d224ee4ed2c49e0b97266bf06795f481b299))
- **code-execution:** Address review on environment listing and held-sandbox pricing by [@tbille](https://github.com/tbille) ([`95be679`](https://github.com/mozilla-ai/otari/commit/95be679e72b3ec3a575a53191c9514c5d8f9268d))
- **code-execution:** List the deployment's environments to a caller with no key, price each through resolve_tool_rate in [#3262](https://github.com/mozilla-ai/otari/pull/3262) by [@tbille](https://github.com/tbille) ([`22f1f13`](https://github.com/mozilla-ai/otari/commit/22f1f131dade3a6c4aae119c804fb44ddb2d03e7))
- **search:** Keep the legacy search fallback in the tools services and off a fetch tool's name in [#3272](https://github.com/mozilla-ai/otari/pull/3272) by [@tbille](https://github.com/tbille) ([`8b51bc0`](https://github.com/mozilla-ai/otari/commit/8b51bc05d31566a458e7f59c07efbbee11705887))


### Features

- **catalog:** Let an operator or organization override a model's details in [#3228](https://github.com/mozilla-ai/otari/pull/3228) by [@daavoo](https://github.com/daavoo) ([`bd87883`](https://github.com/mozilla-ai/otari/commit/bd87883e91b9b1a261d002fa334d9e28bbf473fe))
- **usage:** Report the tool fee separately from the token cost by [@tbille](https://github.com/tbille) ([`f336b84`](https://github.com/mozilla-ai/otari/commit/f336b8445bb95bf5b87da671a680f6d570e58861))
- **tools:** Answer direct search, fetch and code execution with their settled cost in [#3258](https://github.com/mozilla-ai/otari/pull/3258) by [@tbille](https://github.com/tbille) ([`6322ef6`](https://github.com/mozilla-ai/otari/commit/6322ef628ae4bcc2c338f30f1d41d75aba8b07a3))
- **tools:** List search tools to any API key and mark funded direct searches deployment-paid by [@tbille](https://github.com/tbille) ([`b193563`](https://github.com/mozilla-ai/otari/commit/b19356305ef23059791ecdb1d0209a6ee602f95a))
- **code-execution:** Sandbox environments, chosen per run and priced per environment by [@tbille](https://github.com/tbille) ([`d444ce2`](https://github.com/mozilla-ai/otari/commit/d444ce21ac31bd30f97c225886ee2b14d1c82a30))
- **organizations:** Add invitation and membership origin storage in [#3261](https://github.com/mozilla-ai/otari/pull/3261) by [@peteski22](https://github.com/peteski22) ([`74ca2b5`](https://github.com/mozilla-ai/otari/commit/74ca2b554cd55579653b0cbe26aa2c9d096cb9ed))
- **search:** Serve the legacy search backend to direct search with no search tools by [@tbille](https://github.com/tbille) ([`354fe3b`](https://github.com/mozilla-ai/otari/commit/354fe3b12d74b09239a02b1a14c035581241e433))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.46.0...v0.47.0
## [0.46.0](https://github.com/mozilla-ai/otari/releases/tag/v0.46.0) - 2026-11-12



### Bug Fixes

- **end-users:** Refuse Otari-End-User-Budget on a request naming no end user in [#3214](https://github.com/mozilla-ai/otari/pull/3214) by [@daavoo](https://github.com/daavoo) ([`8cf32e2`](https://github.com/mozilla-ai/otari/commit/8cf32e24501c15adb8eac5f1e1522b0eda430b06))
- **repositories:** Create the two singleton rows without a savepoint in [#3218](https://github.com/mozilla-ai/otari/pull/3218) by [@peteski22](https://github.com/peteski22) ([`8d74d4d`](https://github.com/mozilla-ai/otari/commit/8d74d4d850aeb69bb9b11ccc8d2f60cc1dca37d1))
- **end-users:** Point an end-user budget refusal to the ids the key may assign in [#3220](https://github.com/mozilla-ai/otari/pull/3220) by [@daavoo](https://github.com/daavoo) ([`0d2020a`](https://github.com/mozilla-ai/otari/commit/0d2020a71a184eb87f15389a7103f8bb1699aab8))


### Features

- **cors:** Let browser pages call the model endpoints with an API key in [#3192](https://github.com/mozilla-ai/otari/pull/3192) by [@agpituk](https://github.com/agpituk) ([`2cd77e4`](https://github.com/mozilla-ai/otari/commit/2cd77e46300f0c5ae7d4b8aad6d616a21e03f7ac))
- **railway:** Expire uploaded files after a week on new deploys in [#2400](https://github.com/mozilla-ai/otari/pull/2400) by [@peteski22](https://github.com/peteski22) ([`54abdcb`](https://github.com/mozilla-ai/otari/commit/54abdcb8261ac34669196d9762d521eed0f5d1fa))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.45.0...v0.46.0
## [0.45.0](https://github.com/mozilla-ai/otari/releases/tag/v0.45.0) - 2026-11-12



### Bug Fixes

- Name the tool in a tool funding refusal and report it on /tools in [#3105](https://github.com/mozilla-ai/otari/pull/3105) by [@daavoo](https://github.com/daavoo) ([`60538b1`](https://github.com/mozilla-ai/otari/commit/60538b146f54dc35e6a9f1043985474f07c63b9b))
- **responses:** Answer a native provider's response with its cost in [#3153](https://github.com/mozilla-ai/otari/pull/3153) by [@daavoo](https://github.com/daavoo) ([`0c43e27`](https://github.com/mozilla-ai/otari/commit/0c43e270e06d97de54c588e6f855a71a57f74365))
- **chat:** Send a streamed tool loop under one completion id in [#3159](https://github.com/mozilla-ai/otari/pull/3159) by [@daavoo](https://github.com/daavoo) ([`a89ebe7`](https://github.com/mozilla-ai/otari/commit/a89ebe7ff4eb930f9f10d2ed036f278b8b911ae2))
- **messages:** End a Messages stream at message_stop in [#3158](https://github.com/mozilla-ai/otari/pull/3158) by [@daavoo](https://github.com/daavoo) ([`f435c45`](https://github.com/mozilla-ai/otari/commit/f435c452b121aecdf4de3a65dc6ec930d5d4817c))
- **guardrails:** Let a guardrail read tool results, tool calls and answers in [#3149](https://github.com/mozilla-ai/otari/pull/3149) by [@daavoo](https://github.com/daavoo) ([`9ab976f`](https://github.com/mozilla-ai/otari/commit/9ab976f77a54845cdc7417ba5d6b10cf0b3f9346))
- **pricing:** Match a provider's model id that differs only in case by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`5a04508`](https://github.com/mozilla-ai/otari/commit/5a04508c3c05b998858ca959759bc6249c635ea5))
- **catalog:** Find a model type when the id differs only in case in [#3167](https://github.com/mozilla-ai/otari/pull/3167) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`39cc3ad`](https://github.com/mozilla-ai/otari/commit/39cc3ad7af3b19acbd53d134c10935f0a2a91eb0))
- **migrations:** Chain the api-key disabled-reason revision into one head in [#3174](https://github.com/mozilla-ai/otari/pull/3174) by [@peteski22](https://github.com/peteski22) ([`7c4955f`](https://github.com/mozilla-ai/otari/commit/7c4955fcde1904ae445f87bb2e5018a22899eb27))
- **users:** Keep the first deletion time when a user is deleted twice in [#3175](https://github.com/mozilla-ai/otari/pull/3175) by [@peteski22](https://github.com/peteski22) ([`757fb13`](https://github.com/mozilla-ai/otari/commit/757fb13766dbfc4158bc8f2cf4938a4072e30b78))
- **web:** Move the model filters into the actions row in [#3209](https://github.com/mozilla-ai/otari/pull/3209) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`e88852f`](https://github.com/mozilla-ai/otari/commit/e88852ffb7856bd624d8a6cf14cbe42bae7137f2))
- **catalog:** Read models.dev's moderation type as moderation in [#3211](https://github.com/mozilla-ai/otari/pull/3211) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`967443d`](https://github.com/mozilla-ai/otari/commit/967443da32b6dbdb441efb14a1948441d45488c5))
- **update-check:** Accept only https links in a reply, and keep the preset answer in the service by [@agpituk](https://github.com/agpituk) ([`bcb2612`](https://github.com/mozilla-ai/otari/commit/bcb2612c287cdd39ef721fa350cff81a6b220a95))
- **update-check:** Chain the migration after main's head and regenerate the API artifacts by [@agpituk](https://github.com/agpituk) ([`25a9968`](https://github.com/mozilla-ai/otari/commit/25a9968733005157f36b4eb308f5dad2ce538bb1))
- **update-check:** Pick each install's check time from a seed that is never sent by [@tbille](https://github.com/tbille) ([`9f67d3c`](https://github.com/mozilla-ai/otari/commit/9f67d3ca1319cba1c981ce22c004e63bc6a04ea0))
- **update-check:** Ask after setup, snooze a closed prompt, and say what the checks are for by [@tbille](https://github.com/tbille) ([`f7d636e`](https://github.com/mozilla-ai/otari/commit/f7d636ebeab7e883fc4ade0b08d3afe9151dd8d2))
- **update-check:** Chain the migration after main's head by [@tbille](https://github.com/tbille) ([`4861eb9`](https://github.com/mozilla-ai/otari/commit/4861eb9ed76be9bdfeff1d69ce0a37a7eea7f84c))
- **url-safety:** Refuse non-global addresses in the outbound URL checks in [#3212](https://github.com/mozilla-ai/otari/pull/3212) by [@daavoo](https://github.com/daavoo) ([`d2840cd`](https://github.com/mozilla-ai/otari/commit/d2840cd7d6a10687f0485e89b40bea64bb87a8c1))
- **responses:** Refuse stored provider state ids on deployment-paid credentials in [#3215](https://github.com/mozilla-ai/otari/pull/3215) by [@daavoo](https://github.com/daavoo) ([`616915a`](https://github.com/mozilla-ai/otari/commit/616915a61dab1126a46e3970ebf062f63b37daa9))
- **usage:** Settle an abandoned stream in the request cost lookup in [#3080](https://github.com/mozilla-ai/otari/pull/3080) by [@hitakshiA](https://github.com/hitakshiA) ([`e34012c`](https://github.com/mozilla-ai/otari/commit/e34012c4e5be77b05b08ed6a018848fab6968290))
- **database:** Let a rollback undo a first-write savepoint on SQLite by [@hitakshiA](https://github.com/hitakshiA) ([`7b658f3`](https://github.com/mozilla-ai/otari/commit/7b658f327e0f8c3d8648295979bc47a0e18e3666))
- **lint:** Keep a savepoint from holding a module on the transaction baseline by [@hitakshiA](https://github.com/hitakshiA) ([`0b15bcb`](https://github.com/mozilla-ai/otari/commit/0b15bcbac72d7dcce0ff5066caac78f08023060c))
- **lint:** Put the two savepoint repositories main gained on the baseline in [#3102](https://github.com/mozilla-ai/otari/pull/3102) by [@tbille](https://github.com/tbille) ([`cf3168b`](https://github.com/mozilla-ai/otari/commit/cf3168b6b160fa02432a0581b83ca2b4bcc7e847))
- **budgets:** Hold a free model's tool calls on a dollar cap in [#3216](https://github.com/mozilla-ai/otari/pull/3216) by [@daavoo](https://github.com/daavoo) ([`ccd552b`](https://github.com/mozilla-ai/otari/commit/ccd552b925b91dbfef8432cb1488f481c307974b))
- **lint:** Chain the served-models migration after update-check and baseline its savepoint in [#3217](https://github.com/mozilla-ai/otari/pull/3217) by [@tbille](https://github.com/tbille) ([`83b69a9`](https://github.com/mozilla-ai/otari/commit/83b69a94926535d25b6df87177a92b0afe64941a))
- **organizations:** Require consent and respect proven domains on admission in [#3189](https://github.com/mozilla-ai/otari/pull/3189) by [@agpituk](https://github.com/agpituk) ([`e0be8cf`](https://github.com/mozilla-ai/otari/commit/e0be8cfc81e43ae3b01534d8396e5ff19361af62))
- **guardrails:** See past git's global options in a command gate by [@hitakshiA](https://github.com/hitakshiA) ([`92a38f4`](https://github.com/mozilla-ai/otari/commit/92a38f418ee4645b873ecf4a28c596da2979463c))


### Features

- **web:** Drop the Beta badge from Web search and Code execution by [@daavoo](https://github.com/daavoo) ([`4197454`](https://github.com/mozilla-ai/otari/commit/41974544d8dbc288a560bf0c7ec0e8fe64cca94e))
- **gateway:** Search a provider's offered models by name by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`af06654`](https://github.com/mozilla-ai/otari/commit/af06654f8f267ea63f517916749a8c57474e0111))
- **dashboard:** Add a search box to the provider model tables by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`eccde82`](https://github.com/mozilla-ai/otari/commit/eccde82a1e160814e235b961538041353eba3f3d))
- **discovery:** Leave out together models that need a dedicated endpoint in [#3169](https://github.com/mozilla-ai/otari/pull/3169) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`7794349`](https://github.com/mozilla-ai/otari/commit/77943499ea9a2e9c896a411856fec88488dacbe6))
- Add OAuth app connections with PKCE in [#2946](https://github.com/mozilla-ai/otari/pull/2946) by [@cjroth](https://github.com/cjroth) ([`9e68dee`](https://github.com/mozilla-ai/otari/commit/9e68deefe49a6501ec4988f6ada8546cf19d7c4c))
- **tenancy:** Mark the members an organization's own connection provisioned in [#3176](https://github.com/mozilla-ai/otari/pull/3176) by [@peteski22](https://github.com/peteski22) ([`a87818a`](https://github.com/mozilla-ai/otari/commit/a87818ae956425b7cfa03b6b082cee0436d9589a))
- **providers:** Filter a provider's offered models by serving switch by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`7397f07`](https://github.com/mozilla-ai/otari/commit/7397f072032c1fc95dc29146d6ebb7f9b2596fe2))
- **web:** Show only served or unserved models on a provider in [#3208](https://github.com/mozilla-ai/otari/pull/3208) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`c79839a`](https://github.com/mozilla-ai/otari/commit/c79839a0b7166c126e78aa7f59490e4fd77a722c))
- **videos:** Warn when a video's price is far from the provider's charge in [#3210](https://github.com/mozilla-ai/otari/pull/3210) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`a9f7e9d`](https://github.com/mozilla-ai/otari/commit/a9f7e9d55404d264819d77a34a45be08b0628e5c))
- **update-check:** Ask operators to opt in to release and security notifications by [@agpituk](https://github.com/agpituk) ([`5be598a`](https://github.com/mozilla-ai/otari/commit/5be598a0615d56a8d4ab0490825c30494b64b6ee))
- **catalog:** Read a vLLM-format listing under any owned_by in [#3213](https://github.com/mozilla-ai/otari/pull/3213) by [@daavoo](https://github.com/daavoo) ([`7a14f1c`](https://github.com/mozilla-ai/otari/commit/7a14f1c227edc97ebb0b5d52eb9faa0643abdb05))


### Maintenance

- **BREAKING:** **api-keys:** Record why an api key is disabled, not who disabled it in [#3171](https://github.com/mozilla-ai/otari/pull/3171) by [@peteski22](https://github.com/peteski22) ([`db42224`](https://github.com/mozilla-ai/otari/commit/db422245a21a835223ae174613da498f3b2b3f5c))


### Other

- Update agent-session-content.md by [@ssaantunes](https://github.com/ssaantunes) ([`7ac179f`](https://github.com/mozilla-ai/otari/commit/7ac179f794c9ef6640a6ea514c63a07806077f02))
- Update agent-session-content.md by [@ssaantunes](https://github.com/ssaantunes) ([`2725d71`](https://github.com/mozilla-ai/otari/commit/2725d71c935117485b699fe7a5196b8fc81f5bb9))



### New Contributors

- [@cjroth](https://github.com/cjroth) made their first contribution in [#2946](https://github.com/mozilla-ai/otari/pull/2946)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.44.0...v0.45.0
## [0.44.0](https://github.com/mozilla-ai/otari/releases/tag/v0.44.0) - 2026-11-11



### Bug Fixes

- Name the end user's budget on its budget_exceeded refusal in [#3114](https://github.com/mozilla-ai/otari/pull/3114) by [@daavoo](https://github.com/daavoo) ([`5d0212b`](https://github.com/mozilla-ai/otari/commit/5d0212bdfbcf405bcc6ac9ab7db22ccc7d18bd45))
- **feedback:** Add Cancel and a desktop close button to Contact in [#3112](https://github.com/mozilla-ai/otari/pull/3112) by [@jigjigjig](https://github.com/jigjigjig) ([`db09cca`](https://github.com/mozilla-ai/otari/commit/db09cca5270ed26c85a3fd76bba6989154526c28))
- **traces:** Make the session panel's figures and wording agree in [#3117](https://github.com/mozilla-ai/otari/pull/3117) by [@jigjigjig](https://github.com/jigjigjig) ([`77b5673`](https://github.com/mozilla-ai/otari/commit/77b5673ef4274c9e77e53a8408bde5f6db938003))
- **catalog:** Stop listing response_format where Bedrock refuses it in [#3128](https://github.com/mozilla-ai/otari/pull/3128) by [@tbille](https://github.com/tbille) ([`c3d12d1`](https://github.com/mozilla-ai/otari/commit/c3d12d127592322bf66b75525926b8415d18ae00))
- **models:** List an organization key's models under an id that dispatch resolves by [@tbille](https://github.com/tbille) ([`557ddaf`](https://github.com/mozilla-ai/otari/commit/557ddafbf5b50f7d9a665d27c215a3d29ea41be3))
- **errors:** Code a structured-output generation failure as retryable by [@tbille](https://github.com/tbille) ([`dc59529`](https://github.com/mozilla-ai/otari/commit/dc59529a4b807425c275a34ba8f53c4028a6f519))
- **errors:** Keep structured_output_failed when every routed candidate fails it in [#3130](https://github.com/mozilla-ai/otari/pull/3130) by [@tbille](https://github.com/tbille) ([`0ba8031`](https://github.com/mozilla-ai/otari/commit/0ba8031cc29b7af8a912a857771e287021bfabcc))
- **web:** Put the connection's on/off beside it, not inside its credential form in [#3126](https://github.com/mozilla-ai/otari/pull/3126) by [@peteski22](https://github.com/peteski22) ([`b3b267a`](https://github.com/mozilla-ai/otari/commit/b3b267a01236e5ac5eb23b2bb3ebcb28931f35bc))


### Features

- **BREAKING:** **growth:** Report product actions and flow steps through the growth and telemetry seams in [#3050](https://github.com/mozilla-ai/otari/pull/3050) by [@jigjigjig](https://github.com/jigjigjig) ([`7d7c046`](https://github.com/mozilla-ai/otari/commit/7d7c0467d2f42f498838c3b9e66b9e3793e8ecb7))
- **mail:** Let one message name its sender, and quote the From name in [#3111](https://github.com/mozilla-ai/otari/pull/3111) by [@jigjigjig](https://github.com/jigjigjig) ([`76e5a05`](https://github.com/mozilla-ai/otari/commit/76e5a05068503c4562b433d567f33d2636a6e596))
- **identity:** Allow a customer's own OIDC issuer in [#2857](https://github.com/mozilla-ai/otari/pull/2857) by [@peteski22](https://github.com/peteski22) ([`9e6ebc9`](https://github.com/mozilla-ai/otari/commit/9e6ebc9e30f52294cfb9e7f5cc04bb43e3af1a5c))
- **BREAKING:** **billing:** Let the billing port fund subscriptions in [#2824](https://github.com/mozilla-ai/otari/pull/2824) by [@hasangzl](https://github.com/hasangzl) ([`c891691`](https://github.com/mozilla-ai/otari/commit/c89169184f40ea3d71796bb24a3cb340936e04dc))
- **tenancy:** Give an automatically admitted member a workspace in [#3127](https://github.com/mozilla-ai/otari/pull/3127) by [@peteski22](https://github.com/peteski22) ([`1f3e152`](https://github.com/mozilla-ai/otari/commit/1f3e152fa60f5a71482008c845bd019d212d2533))


### Maintenance

- **BREAKING:** **deps:** Raise apron-auth to 0.23 and require a workload audience in [#3106](https://github.com/mozilla-ai/otari/pull/3106) by [@peteski22](https://github.com/peteski22) ([`13f7e30`](https://github.com/mozilla-ai/otari/commit/13f7e3046f7dce88cbc18455cfbc1b79973c5ac9))


### Other

- Update data-collection.md file by [@ssaantunes](https://github.com/ssaantunes) ([`6782122`](https://github.com/mozilla-ai/otari/commit/6782122df8f9db1e802afcb1c97fcb9379605fb9))
- Update agent-session-content.md by [@ssaantunes](https://github.com/ssaantunes) ([`4edd20a`](https://github.com/mozilla-ai/otari/commit/4edd20a1e09a8b68ce5d1b40f3bceea63bdb1cc2))



### New Contributors


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.43.0...v0.44.0
## [0.43.0](https://github.com/mozilla-ai/otari/releases/tag/v0.43.0) - 2026-11-10



### Bug Fixes

- Bill OpenAI Responses web searches by [@daavoo](https://github.com/daavoo) ([`8ee7221`](https://github.com/mozilla-ai/otari/commit/8ee72211fd130bba1391b7b7aff9393daf798b18))
- **auth:** Link the privacy policy beside the terms at signup in [#3095](https://github.com/mozilla-ai/otari/pull/3095) by [@jigjigjig](https://github.com/jigjigjig) ([`28e27a4`](https://github.com/mozilla-ai/otari/commit/28e27a436ac39208342285ae1c9ce41a9425dcd4))
- **pricing:** Keep per-unit prices in a stored models.dev snapshot by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`fa30c88`](https://github.com/mozilla-ai/otari/commit/fa30c8847b42fe3abb43f2d8fdfe959dec4f3563))
- **providers:** Move a seeded rate's unit with its numbers in [#3087](https://github.com/mozilla-ai/otari/pull/3087) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`e555a17`](https://github.com/mozilla-ai/otari/commit/e555a1772ce8d7905f265670f4f63e415ef5d135))
- Bill Gemini Google Search grounding in [#3104](https://github.com/mozilla-ai/otari/pull/3104) by [@daavoo](https://github.com/daavoo) ([`d205180`](https://github.com/mozilla-ai/otari/commit/d20518082f5e7b856cb053cfe4ad50406902d012))


### Features

- Share each member's avatar pick with their organization in [#3092](https://github.com/mozilla-ai/otari/pull/3092) by [@jigjigjig](https://github.com/jigjigjig) ([`98a752e`](https://github.com/mozilla-ai/otari/commit/98a752e9873a7496db84cb9801755a3bc5c63004))
- **models:** Read the models.dev catalog from a configurable base url by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`5ef1be6`](https://github.com/mozilla-ai/otari/commit/5ef1be64222b827204e2fb774104c9e954973cbf))
- **pricing:** Store the catalog of facts a price update downloads by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4bb6381`](https://github.com/mozilla-ai/otari/commit/4bb6381b8da6b76e42ac4c5035bd2d31ec0ea6ba))
- **catalog:** Use the context length vLLM and SGLang servers report in [#3101](https://github.com/mozilla-ai/otari/pull/3101) by [@daavoo](https://github.com/daavoo) ([`9c31dce`](https://github.com/mozilla-ai/otari/commit/9c31dce214f3c3084c07e775ebec736b6ee94540))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.42.0...v0.43.0
## [0.42.0](https://github.com/mozilla-ai/otari/releases/tag/v0.42.0) - 2026-11-10



### Bug Fixes

- **web:** Pin minimatch at 11.0.1 in [#3007](https://github.com/mozilla-ai/otari/pull/3007) by [@mgauz01](https://github.com/mgauz01) ([`23bd910`](https://github.com/mozilla-ai/otari/commit/23bd9106ff872d280162c2a4a0031cb34f11c99f))
- **any-search:** Refuse a Perplexity search type the adapter does not offer in [#3047](https://github.com/mozilla-ai/otari/pull/3047) by [@aittalam](https://github.com/aittalam) ([`1b39b91`](https://github.com/mozilla-ai/otari/commit/1b39b91b20292c32ffd656aaba13afb9a231aca7))
- **guardrails:** Carry the Otari-Guardrails header onto streamed responses in [#2994](https://github.com/mozilla-ai/otari/pull/2994) by [@akshit9162](https://github.com/akshit9162) ([`53930f2`](https://github.com/mozilla-ai/otari/commit/53930f2870d0fd22454c187bfc1880e800a764d0))
- **tools:** Never return or run a gateway tool call cut off mid-write in [#2963](https://github.com/mozilla-ai/otari/pull/2963) by [@hitakshiA](https://github.com/hitakshiA) ([`10e9d49`](https://github.com/mozilla-ai/otari/commit/10e9d4991e34add5857ea23fb62c4dbd22619900))
- **responses:** Keep a JSON schema format's schema field on the wire in [#3026](https://github.com/mozilla-ai/otari/pull/3026) by [@Vidhaankhare16](https://github.com/Vidhaankhare16) ([`5fcfa05`](https://github.com/mozilla-ai/otari/commit/5fcfa05a019f3a826758219ea5b6b918e048663d))
- **tools:** Refuse a code execution call that carries no code in [#3039](https://github.com/mozilla-ai/otari/pull/3039) by [@0xvikram](https://github.com/0xvikram) ([`95a7b9e`](https://github.com/mozilla-ai/otari/commit/95a7b9e13f3c72c4a0c597de27922b915353f861))
- **guardrails:** Send a request-body guardrail's credential to its url in [#3058](https://github.com/mozilla-ai/otari/pull/3058) by [@daavoo](https://github.com/daavoo) ([`54c67f5`](https://github.com/mozilla-ai/otari/commit/54c67f5986b090db1198ebf43f9c879b3f5779a2))
- **mcp:** Pass an embedded resource's text to the model in [#3059](https://github.com/mozilla-ai/otari/pull/3059) by [@daavoo](https://github.com/daavoo) ([`86267db`](https://github.com/mozilla-ai/otari/commit/86267dbf0f22bdeaebad9efdcb6111445c7656a5))
- **errors:** Relay provider 413s as request_too_large in [#3037](https://github.com/mozilla-ai/otari/pull/3037) by [@pcbeingused33](https://github.com/pcbeingused33) ([`36e8e74`](https://github.com/mozilla-ai/otari/commit/36e8e741abfb95049d2bbf9abdfc10d85a6ac3ab))
- **web:** Make the dashboard fit and behave on a phone in [#3061](https://github.com/mozilla-ai/otari/pull/3061) by [@jigjigjig](https://github.com/jigjigjig) ([`5afc924`](https://github.com/mozilla-ai/otari/commit/5afc924c90a806ce99cf330e0a2d6760760de4eb))
- **BREAKING:** **traces:** Open a data key in one round trip, and close the content privacy gaps found reviewing #2614 in [#3038](https://github.com/mozilla-ai/otari/pull/3038) by [@agpituk](https://github.com/agpituk) ([`8f096bb`](https://github.com/mozilla-ai/otari/commit/8f096bbbd074c469c64dd232ec061b59fdee4a11))
- **videos:** Bill a job whose length nobody states by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`798c67e`](https://github.com/mozilla-ai/otari/commit/798c67e461d67c21b71c1ee7a589184d2846be97))
- **audio:** Bill a transcription at the length of its upload in [#3040](https://github.com/mozilla-ai/otari/pull/3040) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`e4a487c`](https://github.com/mozilla-ai/otari/commit/e4a487c5f024d810a258b065a21391712a7b3efe))
- **tools:** Web_access_disabled error code on web-access 403s in [#3056](https://github.com/mozilla-ai/otari/pull/3056) by [@akshit9162](https://github.com/akshit9162) ([`50251c1`](https://github.com/mozilla-ai/otari/commit/50251c15cb728f2e53ba9a297f4ed100e2ed44c1))
- **onboarding:** Ignore generated key files and describe the key's source by [@tbille](https://github.com/tbille) ([`2cf4a1a`](https://github.com/mozilla-ai/otari/commit/2cf4a1abe11954f0423cf70b2cc035c092f3b09f))
- **onboarding:** Ignore a key file for any database name, at any depth by [@tbille](https://github.com/tbille) ([`67d8632`](https://github.com/mozilla-ai/otari/commit/67d86327f24e06e21e7384c7355ac660bcc5d2fe))
- **providers:** Read otari.ai's rate limits and pin the bootstrap flag by [@tbille](https://github.com/tbille) ([`83f19a5`](https://github.com/mozilla-ai/otari/commit/83f19a57f5de0ef0ba2f23efb67b0084fc64dad8))
- **web:** Refresh the provider lists on the first read that finds otari.ai connected by [@tbille](https://github.com/tbille) ([`e7866e4`](https://github.com/mozilla-ai/otari/commit/e7866e44ca564a11638d0e2ac76fb64f5626bcf4))
- **providers:** Price a connected otari.ai model whatever default_pricing says by [@tbille](https://github.com/tbille) ([`60562ad`](https://github.com/mozilla-ai/otari/commit/60562ade24df5fe8da330885f1be87c9c66dc0b5))
- **web:** Re-index catalog ids when a watched otari.ai attempt connects by [@tbille](https://github.com/tbille) ([`9d4cd38`](https://github.com/mozilla-ai/otari/commit/9d4cd383bdc6d3ff9153a5e5ce0c6bb2bbfa01ff))
- **providers:** Show no dataset rate for an otari model while default pricing is off by [@tbille](https://github.com/tbille) ([`307e50a`](https://github.com/mozilla-ai/otari/commit/307e50a3c407658687d2663f132764fc087e354d))
- **web:** Raise the pricing alarm only while a model on offer has no price in [#3077](https://github.com/mozilla-ai/otari/pull/3077) by [@tbille](https://github.com/tbille) ([`1b0a29b`](https://github.com/mozilla-ai/otari/commit/1b0a29bfb293b1452370044def38d5dd2c4887e6))
- **dashboard:** Treat a blank budget as no budget in the policy test by [@daavoo](https://github.com/daavoo) ([`56d51b7`](https://github.com/mozilla-ai/otari/commit/56d51b7dbefb4d2528cedf14e37dbca7d8b35266))
- **routing:** Hold a tenant explain to the organization's reach by [@daavoo](https://github.com/daavoo) ([`322dc8c`](https://github.com/mozilla-ai/otari/commit/322dc8cc787401c987d2dbf3ed7e7892a000392e))
- **dashboard:** Never show a policy test plan for a value not in the field in [#3082](https://github.com/mozilla-ai/otari/pull/3082) by [@daavoo](https://github.com/daavoo) ([`4258e33`](https://github.com/mozilla-ai/otari/commit/4258e33b0aaa5f5273ff9680b10a6b42fb9d33d2))
- **mcp:** Bound the tool result the model reads in [#3088](https://github.com/mozilla-ai/otari/pull/3088) by [@daavoo](https://github.com/daavoo) ([`3c93fb7`](https://github.com/mozilla-ai/otari/commit/3c93fb7af4b31a1f454f0111523e1a2530f835b3))
- Match catalog search words, not provider names by [@daavoo](https://github.com/daavoo) ([`8be5200`](https://github.com/mozilla-ai/otari/commit/8be52009bd76f0e861b7fc5457a48de34260cd39))
- Match a selector's last segment, not its account path in [#3089](https://github.com/mozilla-ai/otari/pull/3089) by [@daavoo](https://github.com/daavoo) ([`763579f`](https://github.com/mozilla-ai/otari/commit/763579f85396d9c516c83c8bab51317525effa3e))
- **pricing:** Settle an OpenRouter completion at the cost it reports by [@daavoo](https://github.com/daavoo) ([`7a0b6b7`](https://github.com/mozilla-ai/otari/commit/7a0b6b7c4e30f8c6aa34acb187dc2982bba061a0))
- **pricing:** Refuse a negative or overflowing reported charge part in [#3093](https://github.com/mozilla-ai/otari/pull/3093) by [@daavoo](https://github.com/daavoo) ([`a28ea00`](https://github.com/mozilla-ai/otari/commit/a28ea003691ed2dbb45f7a1b1dc7bee5df063968))


### Features

- **tools:** Run no call on a tool whose cost tier the provider does not take in [#3044](https://github.com/mozilla-ai/otari/pull/3044) by [@aittalam](https://github.com/aittalam) ([`14f0129`](https://github.com/mozilla-ai/otari/commit/14f01295dced6cd7598841e9ed853111d453f097))
- **any-search:** Add the Perplexity adapter in [#3046](https://github.com/mozilla-ai/otari/pull/3046) by [@aittalam](https://github.com/aittalam) ([`3efc947`](https://github.com/mozilla-ai/otari/commit/3efc9473f5e6cf1fb584e97bf937131573a8e646))
- **dashboard:** List a service key's end users and set its end-user cap in [#3049](https://github.com/mozilla-ai/otari/pull/3049) by [@daavoo](https://github.com/daavoo) ([`d4cc8f9`](https://github.com/mozilla-ai/otari/commit/d4cc8f99ccb07874998bae633340a1c46c838642))
- **videos:** Keep what the provider charged for a completed job by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2b5c39d`](https://github.com/mozilla-ai/otari/commit/2b5c39db537fdd7bcf03820ca0e7dec0faaba68d))
- **onboarding:** Run Otari with one command by [@tbille](https://github.com/tbille) ([`fdf2106`](https://github.com/mozilla-ai/otari/commit/fdf210696666a15539915ac7172afb700ac978c8))
- **onboarding:** Keep a first start's output to the setup link by [@tbille](https://github.com/tbille) ([`3996b63`](https://github.com/mozilla-ai/otari/commit/3996b639d8c096109335df3fef1376bdf7eabd06))
- **onboarding:** Leave successful health probes out of the access log in [#3076](https://github.com/mozilla-ai/otari/pull/3076) by [@tbille](https://github.com/tbille) ([`1ca1e75`](https://github.com/mozilla-ai/otari/commit/1ca1e752df18d2edadd0c955b4440b02035bb644))
- **providers:** Connect a gateway to otari.ai in one click by [@tbille](https://github.com/tbille) ([`97e6b9e`](https://github.com/mozilla-ai/otari/commit/97e6b9ec7c2a4f601ac6f9f984d6fce6acf2a0fc))
- **providers:** Price otari.ai models at the prices otari.ai lists by [@tbille](https://github.com/tbille) ([`735b186`](https://github.com/mozilla-ai/otari/commit/735b186b9fedd2a60cf9d5cd19885eaf8969df0f))
- **routing:** Test a routing policy from the dashboard, on hosted too by [@daavoo](https://github.com/daavoo) ([`d362075`](https://github.com/mozilla-ai/otari/commit/d36207584ab8bf7f1b186073fddf59f69b9ab02f))


### Maintenance

- **BREAKING:** Drop the bundled guardrails container in [#3096](https://github.com/mozilla-ai/otari/pull/3096) by [@daavoo](https://github.com/daavoo) ([`11976d6`](https://github.com/mozilla-ai/otari/commit/11976d60b2c20738b81fbec6d48a7fe508955ac8))



### New Contributors

- [@akshit9162](https://github.com/akshit9162) made their first contribution in [#3056](https://github.com/mozilla-ai/otari/pull/3056)
- [@0xvikram](https://github.com/0xvikram) made their first contribution in [#3039](https://github.com/mozilla-ai/otari/pull/3039)
- [@Vidhaankhare16](https://github.com/Vidhaankhare16) made their first contribution in [#3026](https://github.com/mozilla-ai/otari/pull/3026)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.41.0...v0.42.0
## [0.41.0](https://github.com/mozilla-ai/otari/releases/tag/v0.41.0) - 2026-11-09



### Bug Fixes

- **web:** Mint the setup guide's key on a press and offer the guide once in [#3003](https://github.com/mozilla-ai/otari/pull/3003) by [@daavoo](https://github.com/daavoo) ([`8b9a896`](https://github.com/mozilla-ai/otari/commit/8b9a896311869871532e4f172da27cfd6da67aee))
- **search:** Use the organization key when no search tool can be picked in [#2987](https://github.com/mozilla-ai/otari/pull/2987) by [@daavoo](https://github.com/daavoo) ([`2d1bfc7`](https://github.com/mozilla-ai/otari/commit/2d1bfc7bdaeca68ffe1a53297e662d83e9481245))
- **hook:** Flag every registration and honor CLAUDE_CONFIG_DIR in [#2975](https://github.com/mozilla-ai/otari/pull/2975) by [@peteski22](https://github.com/peteski22) ([`c3a48ca`](https://github.com/mozilla-ai/otari/commit/c3a48ca69d7ffd27c27050e29aafae7212cebec2))
- **budgets:** Name service-key end users by external_id in budget refusals in [#3006](https://github.com/mozilla-ai/otari/pull/3006) by [@LBCron](https://github.com/LBCron) ([`497e07b`](https://github.com/mozilla-ai/otari/commit/497e07baf79c7d1e28ba9331637f16fd74434e0a))
- **web:** Keep the refusal's error code on apiFetch errors in [#2912](https://github.com/mozilla-ai/otari/pull/2912) by [@jigjigjig](https://github.com/jigjigjig) ([`fcb11c0`](https://github.com/mozilla-ai/otari/commit/fcb11c07016eee80c1920dc2224c1c4fc9c2d705))
- **guardrails:** Fail closed when a block guardrail gives no verdict in [#2966](https://github.com/mozilla-ai/otari/pull/2966) by [@hitakshiA](https://github.com/hitakshiA) ([`3c1f78d`](https://github.com/mozilla-ai/otari/commit/3c1f78dfbd78646e94567b53fbda7026928c01ed))
- **web:** Offer org provider keys in member model restrictions in [#2536](https://github.com/mozilla-ai/otari/pull/2536) by [@jigjigjig](https://github.com/jigjigjig) ([`949102b`](https://github.com/mozilla-ai/otari/commit/949102be063611dad4daa6e5eeb391fa046a4d7a))
- **web:** Use Select for visible-label choices inside forms in [#2891](https://github.com/mozilla-ai/otari/pull/2891) by [@jigjigjig](https://github.com/jigjigjig) ([`4cd0864`](https://github.com/mozilla-ai/otari/commit/4cd0864ac51bea21f8452ac2f57a16cf9da669de))
- **web:** Say why a span has no input, and how to keep it in [#2658](https://github.com/mozilla-ai/otari/pull/2658) by [@jigjigjig](https://github.com/jigjigjig) ([`98ceaca`](https://github.com/mozilla-ai/otari/commit/98ceaca26fb7bf391c16361aa18621d32c1d8045))
- **gateway:** Bill a stream the provider cuts mid-response on an estimate in [#2886](https://github.com/mozilla-ai/otari/pull/2886) by [@jigjigjig](https://github.com/jigjigjig) ([`b941f68`](https://github.com/mozilla-ai/otari/commit/b941f68ad26d9852c6a31d33412220b25601e7a1))
- **usage:** Count every round of a gateway tool loop in [#2952](https://github.com/mozilla-ai/otari/pull/2952) by [@hitakshiA](https://github.com/hitakshiA) ([`5eeb98b`](https://github.com/mozilla-ai/otari/commit/5eeb98bd22d4a0896784749eea443a877d88d8d0))
- **tenancy:** Name the workspace_member foreign keys by [@tbille](https://github.com/tbille) ([`59c41c5`](https://github.com/mozilla-ai/otari/commit/59c41c5ec969da0dd3d9c3d6dcb6eabefabbf762))
- **tenancy:** Rename the workspace_member keys and check FK parity in [#2601](https://github.com/mozilla-ai/otari/pull/2601) by [@tbille](https://github.com/tbille) ([`6930094`](https://github.com/mozilla-ai/otari/commit/6930094769058684c8f07010f736ef160aa4f221))
- **guardrails:** Read a # right after a command substitution as part of its word by [@theluckystrike](https://github.com/theluckystrike) ([`887a13d`](https://github.com/mozilla-ai/otari/commit/887a13dc347bf51d510e2177886c7965709bce37))
- **batches:** Price a recorded batch under the instance and model it was created with in [#2663](https://github.com/mozilla-ai/otari/pull/2663) by [@pcbeingused33](https://github.com/pcbeingused33) ([`83b9178`](https://github.com/mozilla-ai/otari/commit/83b9178f3c208af8f5d42f131aaed226a01e9da2))
- **migrations:** Rejoin the two Alembic heads so upgrades run again in [#3020](https://github.com/mozilla-ai/otari/pull/3020) by [@tbille](https://github.com/tbille) ([`ba8be44`](https://github.com/mozilla-ai/otari/commit/ba8be44bdf55edf62735909fa7ca6db125d5c296))
- **api:** Publish an organization price body's rates as optional by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`586acef`](https://github.com/mozilla-ai/otari/commit/586acefd083e489a9593548ddd590bc0baad2e6d))
- Show a zero data retention workspace no provider it refuses by [@tbille](https://github.com/tbille) ([`7f9c120`](https://github.com/mozilla-ai/otari/commit/7f9c12065df20f00795352af7922ed7daa19d7d7))
- Drop a workspace-scoped read of the organization left behind, and give the playground docs a callable model by [@tbille](https://github.com/tbille) ([`14956cf`](https://github.com/mozilla-ai/otari/commit/14956cf20a8c24d5d8bacc8a66a0868cf2615aee))
- Address the review on zero data retention visibility by [@tbille](https://github.com/tbille) ([`6e7d727`](https://github.com/mozilla-ai/otari/commit/6e7d7276d28176013feca45971ae9b77a656adbe))
- **web:** Hold workspace-scoped provider views when what governs them is unknown by [@tbille](https://github.com/tbille) ([`bd7a032`](https://github.com/mozilla-ai/otari/commit/bd7a0324adc93355ff3af7c7fae526e5aa02faf5))
- **web:** Keep a refused provider out of a key's model picker, and no dialog without the policy by [@tbille](https://github.com/tbille) ([`38c7ef7`](https://github.com/mozilla-ai/otari/commit/38c7ef72f72f7dacff598354a8f23ee58897e3c2))
- **web:** Say what a key's model picker could not read, and tie model dialogs to their workspace in [#3015](https://github.com/mozilla-ai/otari/pull/3015) by [@tbille](https://github.com/tbille) ([`8fd41d2`](https://github.com/mozilla-ai/otari/commit/8fd41d249461a247165fd8511ce007aa8226e9d5))
- **pricing:** Seed undated config pricing once across restarts by [@tbille](https://github.com/tbille) ([`dd35d39`](https://github.com/mozilla-ai/otari/commit/dd35d399b474cf5da65ee95aed68e09c4c93baea))
- **pricing:** Compare the rates block and current unit name on restart by [@tbille](https://github.com/tbille) ([`39c2d0e`](https://github.com/mozilla-ai/otari/commit/39c2d0ef96f3d5da054614586f10a5c05e3fbfe7))
- **pricing:** Hand back the startup connection before reading pricing by [@tbille](https://github.com/tbille) ([`1d4ba35`](https://github.com/mozilla-ai/otari/commit/1d4ba35b391f9242d0cdab510c44d3c57b21f6d9))
- **pricing:** Skip only an undated entry whose rates are in force by [@tbille](https://github.com/tbille) ([`ffbe4db`](https://github.com/mozilla-ai/otari/commit/ffbe4dbd744723f46888bb3e760463d2cd39b7dc))
- **pricing:** Write an undated entry a dated sibling would overtake in [#2625](https://github.com/mozilla-ai/otari/pull/2625) by [@tbille](https://github.com/tbille) ([`72dba0b`](https://github.com/mozilla-ai/otari/commit/72dba0bd3b84337b7b25146a4a5f061a2c280a61))


### Features

- **pricing:** Resolve a price's overrides and multipliers by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4338254`](https://github.com/mozilla-ai/otari/commit/4338254b8ea7727c7145ba6031a7ce8ba42b159c))
- **pricing:** Price each request at the rules it meets by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2f6d0aa`](https://github.com/mozilla-ai/otari/commit/2f6d0aac3589a0d37035108a54e7635d2907c642))
- **pricing:** Name the rules that changed each charge line by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`b4e475b`](https://github.com/mozilla-ai/otari/commit/b4e475b0383e004e2ee073a4cca58aa211f8c9c1))
- **pricing:** Price a completion at the service tier it is served at by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`f309d9c`](https://github.com/mozilla-ai/otari/commit/f309d9cd12075a315a4d6f50d5d676b271644bf5))
- **pricing:** Price images and videos at the options they ask for by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`423fe87`](https://github.com/mozilla-ai/otari/commit/423fe8796c7cbdc63ab60dc1d20bb0763b6fd97d))
- **pricing:** Refuse a price rule on a condition models.dev does not list by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`905d7bb`](https://github.com/mozilla-ai/otari/commit/905d7bb53b0e65a07b92fbc714dce8634e92442b))
- **pricing:** Price an anthropic request at the region it ran in in [#2935](https://github.com/mozilla-ai/otari/pull/2935) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`8304d30`](https://github.com/mozilla-ai/otari/commit/8304d30c281d5b5409bfd69656020fa3241a99e1))
- **web:** Give every account an avatar, and a picker to change it in [#2969](https://github.com/mozilla-ai/otari/pull/2969) by [@jigjigjig](https://github.com/jigjigjig) ([`4fe759f`](https://github.com/mozilla-ai/otari/commit/4fe759f2112f507ca74e4206a29a017f25df500a))
- **catalog:** Compare a model's cheapest price within one unit by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`a88049e`](https://github.com/mozilla-ai/otari/commit/a88049ef1157cf90536d6c19149081b82f064d3f))
- **catalog:** Return each price's whole cost block by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`d72c084`](https://github.com/mozilla-ai/otari/commit/d72c084ffad004a9f218794ebc625abe08f3ef94))
- **dashboard:** Price a model in every unit the gateway bills by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`283dd80`](https://github.com/mozilla-ai/otari/commit/283dd80d6724cd0e514e67dac96c5ff3329124d6))
- **dashboard:** Filter the catalog by model kind by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`ac43642`](https://github.com/mozilla-ai/otari/commit/ac436422b25f09151a4373c847b416403dad8169))
- **dashboard:** Show each catalog price in the unit it bills by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2329e52`](https://github.com/mozilla-ai/otari/commit/2329e5262c70fd7d62f14dd932f4b3348a81e746))
- **dashboard:** Show the rules each offering's price carries by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`650cec4`](https://github.com/mozilla-ai/otari/commit/650cec4bb48699a92cb962de3edbe936a88c53f4))
- **api:** List a provider's offered models by kind by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`b4cf8ff`](https://github.com/mozilla-ai/otari/commit/b4cf8ffbc77de45cf9318963ec83706ac205a3a4))
- **dashboard:** Show a provider's models one kind at a time in [#3005](https://github.com/mozilla-ai/otari/pull/3005) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`c7b0e69`](https://github.com/mozilla-ai/otari/commit/c7b0e694899aeec9da1b40bc8c25c3b2f26e62a2))
- **BREAKING:** **feedback:** Rename Feedback to Contact, deliver it through a port, off by default in [#2882](https://github.com/mozilla-ai/otari/pull/2882) by [@jigjigjig](https://github.com/jigjigjig) ([`c609e3f`](https://github.com/mozilla-ai/otari/commit/c609e3fcd7600f49b288b340846c652b6f7bb223))
- **budgets:** Carry end_user in the body of an end user's refusal in [#3019](https://github.com/mozilla-ai/otari/pull/3019) by [@daavoo](https://github.com/daavoo) ([`bb118e5`](https://github.com/mozilla-ai/otari/commit/bb118e5f0ec3384dc5a269fd0dac1a5228420323))
- **dashboard:** Build a request for each catalog route by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4abb802`](https://github.com/mozilla-ai/otari/commit/4abb802c2899627f11a0b9e26aacdbca9428b754))
- **dashboard:** Show the request for each route an offering is served on in [#3023](https://github.com/mozilla-ai/otari/pull/3023) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`e74a036`](https://github.com/mozilla-ai/otari/commit/e74a0362bb37bb65e091eeaed7616a9b6e556f0e))
- **tools:** Let only a tool's configuration choose a provider's cost tier in [#3024](https://github.com/mozilla-ai/otari/pull/3024) by [@aittalam](https://github.com/aittalam) ([`e13e375`](https://github.com/mozilla-ai/otari/commit/e13e37513eb197027f1f516da4a65616c7436abc))



### New Contributors

- [@pcbeingused33](https://github.com/pcbeingused33) made their first contribution in [#2663](https://github.com/mozilla-ai/otari/pull/2663)
- [@LBCron](https://github.com/LBCron) made their first contribution in [#3006](https://github.com/mozilla-ai/otari/pull/3006)
- [@RaYYeR220](https://github.com/RaYYeR220) made their first contribution in [#3004](https://github.com/mozilla-ai/otari/pull/3004)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.40.0...v0.41.0
## [0.40.0](https://github.com/mozilla-ai/otari/releases/tag/v0.40.0) - 2026-11-06



### Bug Fixes

- **web:** Open the public catalog filtered on the list a link names in [#2923](https://github.com/mozilla-ai/otari/pull/2923) by [@jigjigjig](https://github.com/jigjigjig) ([`bba566a`](https://github.com/mozilla-ai/otari/commit/bba566a0c4f90137fee735721d32f733fed71945))
- **routing:** Stop optional params from failing every policy candidate in [#2914](https://github.com/mozilla-ai/otari/pull/2914) by [@daavoo](https://github.com/daavoo) ([`063083f`](https://github.com/mozilla-ai/otari/commit/063083ff913de512f33e58b5bf203149a4b3b771))
- **web:** Save a retried budget's edits and refuse rounded counts in [#2927](https://github.com/mozilla-ai/otari/pull/2927) by [@daavoo](https://github.com/daavoo) ([`f62c64e`](https://github.com/mozilla-ai/otari/commit/f62c64ebf1bd69eedca1fcb1c13ede1e8a31e3a5))
- **providers:** Address review on key request prefixes in [#2934](https://github.com/mozilla-ai/otari/pull/2934) by [@daavoo](https://github.com/daavoo) ([`56125e2`](https://github.com/mozilla-ai/otari/commit/56125e20c7fc1aae6c7023a8e311091e61a3c61b))
- **key:** Address review on the key budget read by [@daavoo](https://github.com/daavoo) ([`b4d4857`](https://github.com/mozilla-ai/otari/commit/b4d4857296823d384bae86ad8aab4500e3cc64e0))
- **search:** Drop the unused SearXNG client and document the adapter in [#2943](https://github.com/mozilla-ai/otari/pull/2943) by [@aittalam](https://github.com/aittalam) ([`eca744c`](https://github.com/mozilla-ai/otari/commit/eca744ccf17f12679e3b10dc7fd5715d8dfbd5c8))
- **guardrails:** Keep a guardrails service's answer out of the gateway log in [#2906](https://github.com/mozilla-ai/otari/pull/2906) by [@hitakshiA](https://github.com/hitakshiA) ([`08e5a35`](https://github.com/mozilla-ai/otari/commit/08e5a35c48c01fe9e16748143f3ed3d434e968f6))
- **web:** Send the auth Help link to the configured documentation by [@jigjigjig](https://github.com/jigjigjig) ([`07d707d`](https://github.com/mozilla-ai/otari/commit/07d707d95447a5d9155b1d0a3a2126db93c4ccee))
- **web:** Share the welcome guide link between Help and the onboarding quickstart by [@jigjigjig](https://github.com/jigjigjig) ([`d135417`](https://github.com/mozilla-ai/otari/commit/d1354173413ac5a1072e5af4d6189c6ef7bddab9))
- **otlp:** Price imported prompt cache once and keep each OTel trace in one priced session in [#2866](https://github.com/mozilla-ai/otari/pull/2866) by [@agpituk](https://github.com/agpituk) ([`bc43068`](https://github.com/mozilla-ai/otari/commit/bc43068f7a06470f65a812b8f0d1fd9a335b87ec))


### Features

- **pricing:** Price a pass-through report at its rate's slot by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`8e44bd0`](https://github.com/mozilla-ai/otari/commit/8e44bd0e7ac4aa079159eb6d2c3907c41fdaa1e4))
- **pricing:** Price a catalog model that has no text price by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`ed11706`](https://github.com/mozilla-ai/otari/commit/ed11706d273de63b6a24e45304296b322424e629))
- **api:** Measure what each pass-through endpoint bills by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`ea070e2`](https://github.com/mozilla-ai/otari/commit/ea070e27283ecf8d33536ea7f5a6ac776cc6898c))
- **pricing:** Price a provider-run search at the model's own rate by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`997bb95`](https://github.com/mozilla-ai/otari/commit/997bb95001f8bd4ec813629ce72026869b6b78bd))
- **web:** Set a budget's token and request limits from the dashboard by [@daavoo](https://github.com/daavoo) ([`0f6ec30`](https://github.com/mozilla-ai/otari/commit/0f6ec3061afec1af231c8676aeb0e04ed6b9da5d))
- **BREAKING:** **providers:** Name an organization key with its own endpoint by a request prefix by [@daavoo](https://github.com/daavoo) ([`f7fa290`](https://github.com/mozilla-ai/otari/commit/f7fa2906c4e3eee716e5e45e77b0eba13ffbce15))
- **key:** Let an API key read its own budget and usage by [@daavoo](https://github.com/daavoo) ([`21cffcc`](https://github.com/mozilla-ai/otari/commit/21cffccc03935ec298fb3448c4cdaa3dc50fa621))
- **any-search:** Add the SearXNG adapter in [#2939](https://github.com/mozilla-ai/otari/pull/2939) by [@aittalam](https://github.com/aittalam) ([`16782b1`](https://github.com/mozilla-ai/otari/commit/16782b1f9dcf93fd2c16e6119cd07c7a8afb244f))
- **any-search:** Add the Synthetic adapter in [#2933](https://github.com/mozilla-ai/otari/pull/2933) by [@daavoo](https://github.com/daavoo) ([`dde0ae1`](https://github.com/mozilla-ai/otari/commit/dde0ae110fd194dfcfba0c263cb2c548bc92268f))
- **tools:** Run every SearXNG search on any-search's SearXNG adapter in [#2940](https://github.com/mozilla-ai/otari/pull/2940) by [@aittalam](https://github.com/aittalam) ([`9788e94`](https://github.com/mozilla-ai/otari/commit/9788e9457b3f1c9c5d8700a018b74ff8044c4a65))
- **tools:** Deprecate web_search_url and web_search_engines in [#2945](https://github.com/mozilla-ai/otari/pull/2945) by [@aittalam](https://github.com/aittalam) ([`6d39709`](https://github.com/mozilla-ai/otari/commit/6d39709590f70c27ab3273a6b1f9b2214c635662))
- **tools:** Warn at startup about what removing the SearXNG settings does in [#2947](https://github.com/mozilla-ai/otari/pull/2947) by [@aittalam](https://github.com/aittalam) ([`6411148`](https://github.com/mozilla-ai/otari/commit/6411148cfd202199e58b64009b6a522b7f1359ef))
- **hook:** Let a person turn their own guardrails off in one repository in [#2925](https://github.com/mozilla-ai/otari/pull/2925) by [@peteski22](https://github.com/peteski22) ([`e2eebfa`](https://github.com/mozilla-ai/otari/commit/e2eebfa0243e6f184a751cc793f5c7f030baeab2))
- **BREAKING:** **audio:** Refuse unpriced speech and return its cost on headers in [#2932](https://github.com/mozilla-ai/otari/pull/2932) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`fe9f2fc`](https://github.com/mozilla-ai/otari/commit/fe9f2fca35b6df203a53460f7ee2a967044ff51b))
- **BREAKING:** **mcp:** Give stored MCP servers access rules for keys and users, with a read-tools preset in [#2897](https://github.com/mozilla-ai/otari/pull/2897) by [@agpituk](https://github.com/agpituk) ([`e9a72e7`](https://github.com/mozilla-ai/otari/commit/e9a72e7c8e7bb1a9bfe79c82cb0643f098488954))



### New Contributors

- [@hitakshiA](https://github.com/hitakshiA) made their first contribution in [#2906](https://github.com/mozilla-ai/otari/pull/2906)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.39.0...v0.40.0
## [0.39.0](https://github.com/mozilla-ai/otari/releases/tag/v0.39.0) - 2026-11-05



### Bug Fixes

- **upload:** Authenticate before parsing multipart bodies in [#2796](https://github.com/mozilla-ai/otari/pull/2796) by [@mikemikimike](https://github.com/mikemikimike) ([`2bdfeca`](https://github.com/mozilla-ai/otari/commit/2bdfeca78e42702ea8f7736a9590a7f023f63757))
- **gateway:** Write an estimated usage row when a client abandons a stream in [#2869](https://github.com/mozilla-ai/otari/pull/2869) by [@jigjigjig](https://github.com/jigjigjig) ([`38f7dd7`](https://github.com/mozilla-ai/otari/commit/38f7dd7b1b497c05f589f1f131279e21a07a2e6c))
- **files:** Read an image in a file block as an image in [#2848](https://github.com/mozilla-ai/otari/pull/2848) by [@daavoo](https://github.com/daavoo) ([`a9a8b74`](https://github.com/mozilla-ai/otari/commit/a9a8b74d289c2095e0c311fe800050940f2ea598))
- **welcome:** Show the Otari router in the chat completion example by [@jigjigjig](https://github.com/jigjigjig) ([`47f2450`](https://github.com/mozilla-ai/otari/commit/47f24507ce41cbec0e267f5d54c13780a7163880))
- **welcome:** Use a catalog id this gateway serves and explain the router by [@jigjigjig](https://github.com/jigjigjig) ([`8dbb82b`](https://github.com/mozilla-ai/otari/commit/8dbb82bc396f6895d764dee60a0cdc3ddc494b1f))
- **welcome:** Put the model listing command in its own block in [#2884](https://github.com/mozilla-ai/otari/pull/2884) by [@jigjigjig](https://github.com/jigjigjig) ([`51b55db`](https://github.com/mozilla-ai/otari/commit/51b55db8329ed0c59175258d21355bcdae49c54d))
- **web:** Name every add-provider picker option from the dashboard's own map first by [@jigjigjig](https://github.com/jigjigjig) ([`ef54a14`](https://github.com/mozilla-ai/otari/commit/ef54a14d13252a3705694b19ec4163a73c7db5db))
- **web:** Keep the gateway's provider name searchable in the picker in [#2885](https://github.com/mozilla-ai/otari/pull/2885) by [@jigjigjig](https://github.com/jigjigjig) ([`408595e`](https://github.com/mozilla-ai/otari/commit/408595ed04ea7967472ada4c4c8e443641844f8d))
- **web:** Match the catalog header lockup to the sign-in size in [#2887](https://github.com/mozilla-ai/otari/pull/2887) by [@jigjigjig](https://github.com/jigjigjig) ([`ab91361`](https://github.com/mozilla-ai/otari/commit/ab913611eca06f5c6e9f204f4c834e0171937a13))
- **web:** Keep edit dialogs mounted so they animate out on close by [@jigjigjig](https://github.com/jigjigjig) ([`d4c7450`](https://github.com/mozilla-ai/otari/commit/d4c7450baf0f668a25439d1a150cb25da1e6c217))
- **web:** Release an edit dialog's row once its exit is over in [#2888](https://github.com/mozilla-ai/otari/pull/2888) by [@jigjigjig](https://github.com/jigjigjig) ([`5454bb9`](https://github.com/mozilla-ai/otari/commit/5454bb9cf50cfc3be3c25d2f45e1d4187840bd54))
- **usage:** Keep the model's pricing rules through a manual reprice by [@jigjigjig](https://github.com/jigjigjig) ([`6186334`](https://github.com/mozilla-ai/otari/commit/6186334b2094ddb32ed4ab9dd2c36e64f1138813))
- **usage:** Always qualify the manual reprice key so a colon in the model id is not read as a provider in [#2890](https://github.com/mozilla-ai/otari/pull/2890) by [@jigjigjig](https://github.com/jigjigjig) ([`076b584`](https://github.com/mozilla-ai/otari/commit/076b584aa722fcf8cc3d86cad12717c6623767a1))
- **pricing:** Read a Bedrock version suffix as part of the model id when judging Claude by [@jigjigjig](https://github.com/jigjigjig) ([`b6827e5`](https://github.com/mozilla-ai/otari/commit/b6827e5e26a3e029426f2b0e605246b03761e3d7))
- **pricing:** Cover a Bedrock context-window suffix and tighten the version match in [#2892](https://github.com/mozilla-ai/otari/pull/2892) by [@jigjigjig](https://github.com/jigjigjig) ([`a3b41a9`](https://github.com/mozilla-ai/otari/commit/a3b41a9e4131cc80b26ae93108bcc722d3553f64))
- **web:** Give a filter chip's dismiss a 44px touch target on touch screens by [@jigjigjig](https://github.com/jigjigjig) ([`3c7a17c`](https://github.com/mozilla-ai/otari/commit/3c7a17c7f8c99c025787a2d3c63b31ee3530628d))
- **web:** Scope the touch row gap to rows with chips and refresh the stale notes in [#2893](https://github.com/mozilla-ai/otari/pull/2893) by [@jigjigjig](https://github.com/jigjigjig) ([`f1019a3`](https://github.com/mozilla-ai/otari/commit/f1019a39c13fd027133cbbdb9077619e8aef26ac))
- **web:** Stop Tailwind scanning test files for class names by [@jigjigjig](https://github.com/jigjigjig) ([`48cc77d`](https://github.com/mozilla-ai/otari/commit/48cc77dc72bec03ac4619d0aafab895cc6562b03))
- **web:** Drop safe-area insets that do nothing without viewport-fit=cover by [@jigjigjig](https://github.com/jigjigjig) ([`0ca6564`](https://github.com/mozilla-ai/otari/commit/0ca65647483e531c5ed1d3500860c41470d75111))
- **pricing:** Restore models_dev_unit, which the unit meters call in [#2915](https://github.com/mozilla-ai/otari/pull/2915) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`acef4e1`](https://github.com/mozilla-ai/otari/commit/acef4e1f2988330617c1ad654e7eec270bacf686))
- **pricing:** Refuse an organization's own rate for code execution in [#2918](https://github.com/mozilla-ai/otari/pull/2918) by [@aittalam](https://github.com/aittalam) ([`f0323ee`](https://github.com/mozilla-ai/otari/commit/f0323eeca1b1f4ae1f3a890952191e79e46cc2be))


### Features

- **providers:** Let operators declare a provider zero data retention in [#2880](https://github.com/mozilla-ai/otari/pull/2880) by [@tbille](https://github.com/tbille) ([`8a7d34b`](https://github.com/mozilla-ai/otari/commit/8a7d34b994cc3d5fab72e26a5314e39f931baef9))
- **tools:** Resolve and run a direct fetch, and let allowed_tools name fetch tools in [#2877](https://github.com/mozilla-ai/otari/pull/2877) by [@aittalam](https://github.com/aittalam) ([`60112bf`](https://github.com/mozilla-ai/otari/commit/60112bfcb15989502b1a5d0fdc27f409a50b4ea3))
- **pricing:** Read and write a cost block in the document's shape by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`36b78d2`](https://github.com/mozilla-ai/otari/commit/36b78d21bf0ad18129669d6317b69562c5d3913d))
- **pricing:** Store every price as the cost block it is by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`36a28d2`](https://github.com/mozilla-ai/otari/commit/36a28d262416d02724c0a3351b215ee6068c8dc1))
- **pricing:** Seed the catalog's cost block into a hosted model's rate by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`83f4a32`](https://github.com/mozilla-ai/otari/commit/83f4a32124e3b30ecc8400894ec860e04424ecec))
- **pricing:** Accept and return rates on the pricing api and in config in [#2862](https://github.com/mozilla-ai/otari/pull/2862) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`fa9609d`](https://github.com/mozilla-ai/otari/commit/fa9609dc48295f5f1b03b10d36607088eff363ea))
- **api:** Add POST /api/v1/fetch, the direct fetch endpoint in [#2878](https://github.com/mozilla-ai/otari/pull/2878) by [@aittalam](https://github.com/aittalam) ([`2916b56`](https://github.com/mozilla-ai/otari/commit/2916b56a5b4a3e96e032455a58e7811d69858480))
- Let organization admins choose which providers and models each workspace may use in [#2883](https://github.com/mozilla-ai/otari/pull/2883) by [@tbille](https://github.com/tbille) ([`3cca8d6`](https://github.com/mozilla-ai/otari/commit/3cca8d6759e3b91c1f6817a8d53d4e3a80e0866e))
- **pricing:** Meter a quantity in any models.dev price unit in [#2905](https://github.com/mozilla-ai/otari/pull/2905) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`fa39fc9`](https://github.com/mozilla-ai/otari/commit/fa39fc9d1265fd3e7b267404eab63c3bc0b99f50))
- List each search and fetch tool with its price in [#2910](https://github.com/mozilla-ai/otari/pull/2910) by [@aittalam](https://github.com/aittalam) ([`87cf729`](https://github.com/mozilla-ai/otari/commit/87cf7294271f81338dcc08561a6623fee30148ba))
- **dashboard:** Show each web tool at the price the listing gives in [#2911](https://github.com/mozilla-ai/otari/pull/2911) by [@aittalam](https://github.com/aittalam) ([`8a0f4c1`](https://github.com/mozilla-ai/otari/commit/8a0f4c1a7dc4b015bff35f3c806e05b0d6de0cf8))
- **pricing:** Price a video by the second by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`13493c9`](https://github.com/mozilla-ai/otari/commit/13493c9e952def7bf2c56ae0c8cf741858e0826c))
- **inference:** Record the video jobs callers start by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`0c1336b`](https://github.com/mozilla-ai/otari/commit/0c1336bc170622cc4bf565246346e3446ca67ed3))
- **api:** Add the videos endpoint by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`7d4c439`](https://github.com/mozilla-ai/otari/commit/7d4c4395c2281436a5a06133d56af3a68a9e93d8))
- **images:** Return the settled cost inline on generations and edits in [#2913](https://github.com/mozilla-ai/otari/pull/2913) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`5e91548`](https://github.com/mozilla-ai/otari/commit/5e91548569a422c65865439b6bc838087991ba40))
- **growth:** Report sign-ins and an organization's first guardrail in [#2922](https://github.com/mozilla-ai/otari/pull/2922) by [@tbille](https://github.com/tbille) ([`b6a4a54`](https://github.com/mozilla-ai/otari/commit/b6a4a5417e1a02c7eda8d1dcb5ae79ef1656df2b))



### New Contributors

- [@AndriyAmaro](https://github.com/AndriyAmaro) made their first contribution in [#2894](https://github.com/mozilla-ai/otari/pull/2894)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.38.0...v0.39.0
## [0.38.0](https://github.com/mozilla-ai/otari/releases/tag/v0.38.0) - 2026-11-04



### Bug Fixes

- **health-checks:** Switch off a model its provider refuses during a run in [#2846](https://github.com/mozilla-ai/otari/pull/2846) by [@daavoo](https://github.com/daavoo) ([`11e2b45`](https://github.com/mozilla-ai/otari/commit/11e2b45888727baf31bbd1a9f9f22bc32c66fcd2))
- **web:** Give Amazon Bedrock its own provider mark in [#2828](https://github.com/mozilla-ai/otari/pull/2828) by [@jigjigjig](https://github.com/jigjigjig) ([`afa6284`](https://github.com/mozilla-ai/otari/commit/afa62845b85fd160d3c255f47f61673cc7df6af0))
- **web:** Keep focus in the table after a confirmed delete in [#2852](https://github.com/mozilla-ai/otari/pull/2852) by [@jigjigjig](https://github.com/jigjigjig) ([`e3c089f`](https://github.com/mozilla-ai/otari/commit/e3c089f1f50f294213387a06265b71b1937f97b3))


### Features

- **BREAKING:** **pricing:** Spell every price unit as models.dev does by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`aad0587`](https://github.com/mozilla-ai/otari/commit/aad05873fe9bb09f3a6b896552632eab85562cd2))
- **dashboard:** Name a price unit as the API does in [#2820](https://github.com/mozilla-ai/otari/pull/2820) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`887ec8e`](https://github.com/mozilla-ai/otari/commit/887ec8e8bb9991483ec2dde925336e9371df5373))
- **tools:** Bill the pages a search reads as fetches on the instance that read them in [#2831](https://github.com/mozilla-ai/otari/pull/2831) by [@aittalam](https://github.com/aittalam) ([`21296f1`](https://github.com/mozilla-ai/otari/commit/21296f1e03fdd2ffabb6b4f7a7190b9d89679d21))
- **BREAKING:** **tools:** Refuse a search whose pages an unpriced fetch tool would read in [#2832](https://github.com/mozilla-ai/otari/pull/2832) by [@aittalam](https://github.com/aittalam) ([`fa0876a`](https://github.com/mozilla-ai/otari/commit/fa0876ac32ca16cc14133e8b83c563919f984f59))
- **traces:** Keep the content of routed requests that ask for it in [#2685](https://github.com/mozilla-ai/otari/pull/2685) by [@agpituk](https://github.com/agpituk) ([`d849d42`](https://github.com/mozilla-ai/otari/commit/d849d426b284c537fbd5de5e437c2dd86691531c))
- **images:** Add the image edit endpoint in [#2868](https://github.com/mozilla-ai/otari/pull/2868) by [@KevinGallaccio](https://github.com/KevinGallaccio) ([`bff9dab`](https://github.com/mozilla-ai/otari/commit/bff9dab802097b90a6891a305cb7cd0f2bfc7d59))



### New Contributors

- [@KevinGallaccio](https://github.com/KevinGallaccio) made their first contribution in [#2868](https://github.com/mozilla-ai/otari/pull/2868)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.37.0...v0.38.0
## [0.37.0](https://github.com/mozilla-ai/otari/releases/tag/v0.37.0) - 2026-11-04



### Bug Fixes

- **dashboard:** Stop a filter below the fold scrolling the shell away in [#2817](https://github.com/mozilla-ai/otari/pull/2817) by [@peteski22](https://github.com/peteski22) ([`c96d0fa`](https://github.com/mozilla-ai/otari/commit/c96d0fac6453e81629bb915baf4c922656cff37e))
- **provider-endpoints:** Point a private api_base at hosted providers in [#2830](https://github.com/mozilla-ai/otari/pull/2830) by [@daavoo](https://github.com/daavoo) ([`9030c46`](https://github.com/mozilla-ai/otari/commit/9030c46d474b7ff01dbdfae454be33ab7ebc02ed))


### Features

- **pricing:** Name every price unit in one module by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`dcfc6a3`](https://github.com/mozilla-ai/otari/commit/dcfc6a308b74d20c7971b98321283050aa30187d))
- **catalog:** Note a v2 price unit the reader does not know by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`a948107`](https://github.com/mozilla-ai/otari/commit/a94810723e625910cd18e3862fd5da31de6bf380))
- **pricing:** Accept every price unit on the pricing routes in [#2812](https://github.com/mozilla-ai/otari/pull/2812) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`8c2b6f9`](https://github.com/mozilla-ai/otari/commit/8c2b6f92fdf71901036d81500380bbcaa02e198e))
- **pricing:** Give each stored search and fetch tool with no price the otari: price in force in [#2808](https://github.com/mozilla-ai/otari/pull/2808) by [@aittalam](https://github.com/aittalam) ([`91483b2`](https://github.com/mozilla-ai/otari/commit/91483b2f472c5869bda27a8a4b236b9ebc4b4965))
- **any-search:** Add the Serply adapter in [#2341](https://github.com/mozilla-ai/otari/pull/2341) by [@googio](https://github.com/googio) ([`39a2ae8`](https://github.com/mozilla-ai/otari/commit/39a2ae847c51eb2ae668bf7f8755a03d5eb7d7c8))
- **BREAKING:** **pricing:** Price each search and fetch tool by its own price alone in [#2809](https://github.com/mozilla-ai/otari/pull/2809) by [@aittalam](https://github.com/aittalam) ([`f9be6d4`](https://github.com/mozilla-ai/otari/commit/f9be6d4ec0a943bb1578bfe82ce2e7edf1500c55))
- **any-search,any-fetch:** Send a User-Agent naming the library from every provider in [#2825](https://github.com/mozilla-ai/otari/pull/2825) by [@aittalam](https://github.com/aittalam) ([`bcc2f97`](https://github.com/mozilla-ai/otari/commit/bcc2f9717a5fc0d8ad1a0c782d6d112a194557aa))
- **dashboard:** Show each search and fetch tool at its own price in [#2810](https://github.com/mozilla-ai/otari/pull/2810) by [@aittalam](https://github.com/aittalam) ([`7842259`](https://github.com/mozilla-ai/otari/commit/7842259ec1fc14fdb01205e6b78e5f77bead0ca4))
- **any-search,any-fetch:** Give each library a version of its own in [#2827](https://github.com/mozilla-ai/otari/pull/2827) by [@aittalam](https://github.com/aittalam) ([`022679a`](https://github.com/mozilla-ai/otari/commit/022679a88b8f05570b5dd99f677f37452e3e2aa5))


### Maintenance

- **BREAKING:** **routing:** Remove the learned kNN and noop routers in [#2829](https://github.com/mozilla-ai/otari/pull/2829) by [@daavoo](https://github.com/daavoo) ([`9308f41`](https://github.com/mozilla-ai/otari/commit/9308f413da24505a5757ac8039af86380d680222))


### Performance

- **pricing:** Cache stored rates per process for 30 seconds in [#2804](https://github.com/mozilla-ai/otari/pull/2804) by [@daavoo](https://github.com/daavoo) ([`a733d88`](https://github.com/mozilla-ai/otari/commit/a733d887246df588286076fd31427abfdb5afb22))



### New Contributors

- [@googio](https://github.com/googio) made their first contribution in [#2341](https://github.com/mozilla-ai/otari/pull/2341)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.36.0...v0.37.0
## [0.36.0](https://github.com/mozilla-ai/otari/releases/tag/v0.36.0) - 2026-11-03



### Bug Fixes

- **guardrails:** Say why a verdict has no result in the otari-guardrails header by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`40d44a1`](https://github.com/mozilla-ai/otari/commit/40d44a1cdfc24a292cd1fd85fb0e3302bb6b8822))
- **guardrails:** Let any api key read the guardrail profile list in [#2763](https://github.com/mozilla-ai/otari/pull/2763) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`27bbe27`](https://github.com/mozilla-ai/otari/commit/27bbe2741b6f48d1344a08343a7f11fcd0eb80d4))
- **url-safety:** Validate a URL's shape before its address in [#2764](https://github.com/mozilla-ai/otari/pull/2764) by [@peteski22](https://github.com/peteski22) ([`c395ade`](https://github.com/mozilla-ai/otari/commit/c395adedecb77411028fd75a8254e583bac45cdb))
- **catalog:** Keep the last good models.dev catalog when a fetch fails by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`6f3bd57`](https://github.com/mozilla-ai/otari/commit/6f3bd577c4883a4798b27d4fc5cb83b7bdf25518))
- **guardrails:** Warn on a when_changed glob that matches no file in [#2648](https://github.com/mozilla-ai/otari/pull/2648) by [@praann07](https://github.com/praann07) ([`a9f8966`](https://github.com/mozilla-ai/otari/commit/a9f896688ec6149dc54361dd883f37394d88407f))
- **catalog:** Find vertex claude models where models.dev v2 lists them by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4493f53`](https://github.com/mozilla-ai/otari/commit/4493f53323f76d52dbf9632da06eaa4ae74de350))
- **models:** Say what kind each model is, and switch off models providers refuse in [#2754](https://github.com/mozilla-ai/otari/pull/2754) by [@daavoo](https://github.com/daavoo) ([`2b8a3e0`](https://github.com/mozilla-ai/otari/commit/2b8a3e075899efe14f552c9e2b63486cfa6b0fb9))
- **web:** Give the sign-in error its own line on narrow screens in [#2780](https://github.com/mozilla-ai/otari/pull/2780) by [@jigjigjig](https://github.com/jigjigjig) ([`ad0c1cd`](https://github.com/mozilla-ai/otari/commit/ad0c1cd794b6f2d24b970b8f8b0ce46e09134ead))
- **dashboard:** Let request snippets name the API's own host in [#2779](https://github.com/mozilla-ai/otari/pull/2779) by [@daavoo](https://github.com/daavoo) ([`fb49f6b`](https://github.com/mozilla-ai/otari/commit/fb49f6b526440de33d01d79a2dbf3b4c1a24994b))
- **tools:** List a tool the key's workspace does not allow as unavailable in [#2772](https://github.com/mozilla-ai/otari/pull/2772) by [@daavoo](https://github.com/daavoo) ([`68785f6`](https://github.com/mozilla-ai/otari/commit/68785f657eab93587cee67c0ceb727e7e403ceb5))
- **files:** Read OpenAI container files through any-llm in [#2805](https://github.com/mozilla-ai/otari/pull/2805) by [@daavoo](https://github.com/daavoo) ([`c279c62`](https://github.com/mozilla-ai/otari/commit/c279c6268cc1e4d58140d021a8aef5c023f3f55a))


### Features

- **dashboard:** Simplify the Overview's controls in [#2744](https://github.com/mozilla-ai/otari/pull/2744) by [@daavoo](https://github.com/daavoo) ([`e4a16cc`](https://github.com/mozilla-ai/otari/commit/e4a16cc8978a3e66863e219f6d8790d1610d945b))
- **chat:** Report code execution and MCP calls in otari_tool_calls in [#2752](https://github.com/mozilla-ai/otari/pull/2752) by [@daavoo](https://github.com/daavoo) ([`03d2d0f`](https://github.com/mozilla-ai/otari/commit/03d2d0f8ed6a28e5a734c49050ba582cbf95fdd1))
- **routing:** Show the catalog order with prices and who named a provider on Automatic fallback in [#2743](https://github.com/mozilla-ai/otari/pull/2743) by [@daavoo](https://github.com/daavoo) ([`8e74c53`](https://github.com/mozilla-ai/otari/commit/8e74c536a9894b569a526913573640356fa77c78))
- **dashboard:** Adopt the Otari by Mozilla AI logo in [#2753](https://github.com/mozilla-ai/otari/pull/2753) by [@jigjigjig](https://github.com/jigjigjig) ([`146c6fa`](https://github.com/mozilla-ai/otari/commit/146c6fa53572909d4c9c794ad1d492c5eb54bec4))
- **web:** Stop showing the list price beside a model's rates in [#2714](https://github.com/mozilla-ai/otari/pull/2714) by [@tbille](https://github.com/tbille) ([`a944deb`](https://github.com/mozilla-ai/otari/commit/a944deb6560d8d24670375b1de800ff7e4627f5e))
- **routing:** Improve automatic selection and sticky sessions in [#2572](https://github.com/mozilla-ai/otari/pull/2572) by [@hasangzl](https://github.com/hasangzl) ([`2bdf162`](https://github.com/mozilla-ai/otari/commit/2bdf1620ae545d1bcf84a40c4fd93bce45ddc6d2))
- **tools:** Let a workspace pin who runs provider web search and fetch in [#2756](https://github.com/mozilla-ai/otari/pull/2756) by [@daavoo](https://github.com/daavoo) ([`1142145`](https://github.com/mozilla-ai/otari/commit/11421456f5f261dd82200d5fa86e63e75300319b))
- **catalog:** Name what the models.dev reader could not read by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`b74eb5f`](https://github.com/mozilla-ai/otari/commit/b74eb5fc197bdeca194bd5da1129b15a2646e7d2))
- **catalog:** Refuse a models.dev download the gateway cannot read in [#2768](https://github.com/mozilla-ai/otari/pull/2768) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`257380d`](https://github.com/mozilla-ai/otari/commit/257380da15a8782ef5ae4c5c71a201fc6e9a4137))
- **web:** Add an overlay seam under a refused password sign-in in [#2770](https://github.com/mozilla-ai/otari/pull/2770) by [@jigjigjig](https://github.com/jigjigjig) ([`b55872e`](https://github.com/mozilla-ai/otari/commit/b55872e05c4317b9e0b29b6d042e7c199ef1965a))
- **catalog:** Read the models.dev v2 document into the typed catalog by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`d438fc1`](https://github.com/mozilla-ai/otari/commit/d438fc1e63df4a6b5bd164995479dbe307e742ad))
- **catalog:** Fetch the models.dev v2 catalog and fall back to v1 by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`fa37536`](https://github.com/mozilla-ai/otari/commit/fa375364ffb5b082a8a6e46feb20423722ce5bec))
- **pricing:** Cut the bundled price snapshot from models.dev v2 in [#2771](https://github.com/mozilla-ai/otari/pull/2771) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`1e5767a`](https://github.com/mozilla-ai/otari/commit/1e5767a4d469e1ec1d31a035bd52826330e96d7e))
- **routing:** Let an API key teach and read its own routing memory in [#2766](https://github.com/mozilla-ai/otari/pull/2766) by [@hasangzl](https://github.com/hasangzl) ([`f764f1e`](https://github.com/mozilla-ai/otari/commit/f764f1e90b8bf984f59ebacecedeb795889414da))
- **tools:** Let a workspace fall back to the deployment's tool when its organization has no default in [#2783](https://github.com/mozilla-ai/otari/pull/2783) by [@aittalam](https://github.com/aittalam) ([`d5fd041`](https://github.com/mozilla-ai/otari/commit/d5fd041e0762fb99da03d11ce3c0fa6dc061686a))
- **dashboard:** Add the organization's web search providers page in [#2784](https://github.com/mozilla-ai/otari/pull/2784) by [@aittalam](https://github.com/aittalam) ([`a7a225f`](https://github.com/mozilla-ai/otari/commit/a7a225fe02df93fb3bd36df9a14f806e2933d5c8))
- **dashboard:** Add and edit an organization's web search keys in [#2785](https://github.com/mozilla-ai/otari/pull/2785) by [@aittalam](https://github.com/aittalam) ([`503487c`](https://github.com/mozilla-ai/otari/commit/503487cb657c42733e8f927dcb5fecf7ec399c6d))
- **dashboard:** Choose a workspace's web search keys on Tools > Web search in [#2786](https://github.com/mozilla-ai/otari/pull/2786) by [@aittalam](https://github.com/aittalam) ([`9705337`](https://github.com/mozilla-ai/otari/commit/97053379171a73f903b3fd65f1c5dfec415ee579))
- **catalog:** Store the typed models.dev catalog as json and read it back by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`6ea560e`](https://github.com/mozilla-ai/otari/commit/6ea560ea0e303367db8807b1c895d39381523211))
- **pricing:** Bundle the whole models.dev catalog, not its price fields by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`b6d1012`](https://github.com/mozilla-ai/otari/commit/b6d101296fa76a2b96749271615a02d230059341))
- **catalog:** Serve the bundled model facts until models.dev is fetched by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`0110592`](https://github.com/mozilla-ai/otari/commit/0110592fc218405074cc0e4461d27fa9a685d4cc))
- **catalog:** Store the downloaded models.dev catalog for every worker in [#2787](https://github.com/mozilla-ai/otari/pull/2787) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`3db4f8a`](https://github.com/mozilla-ai/otari/commit/3db4f8a0b098a89fa34618c52f2ddbe7ce445dac))
- **catalog:** Read a models.dev v1 model as having no type by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`65aa763`](https://github.com/mozilla-ai/otari/commit/65aa7639c02228372adc8f0a02ba378a82bfe0f7))
- **catalog:** Read the model kind from the models.dev v2 type by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`e637661`](https://github.com/mozilla-ai/otari/commit/e6376617bad9e3856ea008e40b0d11a62e568a43))
- **catalog:** Name each catalog model's kind and filter by it by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`22ad6c8`](https://github.com/mozilla-ai/otari/commit/22ad6c842fdac9ce81ca21cb9e4db30396d44c91))
- **health-checks:** Ask a model's kind before checking it as chat in [#2800](https://github.com/mozilla-ai/otari/pull/2800) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`69f0872`](https://github.com/mozilla-ai/otari/commit/69f0872570e17ff25d80ecf87edbeec30a3f74df))
- **end-users:** Return each end-user budget's name and limits in [#2806](https://github.com/mozilla-ai/otari/pull/2806) by [@daavoo](https://github.com/daavoo) ([`89eea2c`](https://github.com/mozilla-ai/otari/commit/89eea2cd8f4f7c5955f5fa6d976a27f16fb1e3bd))
- **tools:** Add POST /api/v1/code/execute to run code without a model in [#2803](https://github.com/mozilla-ai/otari/pull/2803) by [@daavoo](https://github.com/daavoo) ([`2e5ba3b`](https://github.com/mozilla-ai/otari/commit/2e5ba3b50508573389079e35371a876a9b0babbc))
- **catalog:** Map each models.dev protocol to the otari route that serves it by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`62dafe9`](https://github.com/mozilla-ai/otari/commit/62dafe93a61cb8ab4f4bbcb9b13fe2bc842c5eef))
- **catalog:** Name the otari routes that serve each catalog model by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`5b94c99`](https://github.com/mozilla-ai/otari/commit/5b94c994a508cb250137f0b7d3b02745bf191f9a))
- **catalog:** Name the otari routes that serve each catalog offering in [#2802](https://github.com/mozilla-ai/otari/pull/2802) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`1d0895b`](https://github.com/mozilla-ai/otari/commit/1d0895b4cf0199ef1e699c49b0b8a499b09558a9))
- **dashboard:** Let a Hugging Face provider key bill an organization in [#2687](https://github.com/mozilla-ai/otari/pull/2687) by [@Sharlie89](https://github.com/Sharlie89) ([`ca0231e`](https://github.com/mozilla-ai/otari/commit/ca0231e6e1694c6cee8bf7467779183b48739981))
- **admin:** Let an operator block email addresses and domains in [#2807](https://github.com/mozilla-ai/otari/pull/2807) by [@tbille](https://github.com/tbille) ([`a495a20`](https://github.com/mozilla-ai/otari/commit/a495a2072aac4ad8727c9ada65c7bd96c1faf5f2))


### Performance

- Resolve request dependencies on the event loop in [#2757](https://github.com/mozilla-ai/otari/pull/2757) by [@daavoo](https://github.com/daavoo) ([`4adf460`](https://github.com/mozilla-ai/otari/commit/4adf4608dedf3160a4ee67678ae69a8880b1f053))



### New Contributors

- [@praann07](https://github.com/praann07) made their first contribution in [#2648](https://github.com/mozilla-ai/otari/pull/2648)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.35.0...v0.36.0
## [0.35.0](https://github.com/mozilla-ai/otari/releases/tag/v0.35.0) - 2026-10-31



### Bug Fixes

- **models:** Omit unknown fields from the model responses in [#2674](https://github.com/mozilla-ai/otari/pull/2674) by [@peteski22](https://github.com/peteski22) ([`28448d5`](https://github.com/mozilla-ai/otari/commit/28448d575f99488c2e95ccf089110ebf7d722fb7))
- **routing:** Hold the tool-loop stream for its first chunk too in [#2686](https://github.com/mozilla-ai/otari/pull/2686) by [@Sharlie89](https://github.com/Sharlie89) ([`51442c4`](https://github.com/mozilla-ai/otari/commit/51442c4979405b7705c55c0948896e05b7eb2ed5))
- **routing:** Read spend ceilings in budget conditions in [#2715](https://github.com/mozilla-ai/otari/pull/2715) by [@daavoo](https://github.com/daavoo) ([`495aa81`](https://github.com/mozilla-ai/otari/commit/495aa811cc246ae6c2cdc42327a7256ce44e6c13))
- **budgets:** Hold each gateway-run tool call before it runs in [#2718](https://github.com/mozilla-ai/otari/pull/2718) by [@daavoo](https://github.com/daavoo) ([`cbce849`](https://github.com/mozilla-ai/otari/commit/cbce8491d5d526bf8d223cfa3683b037ed52bd97))
- **dashboard:** Open a request by its Otari-Request-ID in [#2734](https://github.com/mozilla-ai/otari/pull/2734) by [@daavoo](https://github.com/daavoo) ([`127e0d2`](https://github.com/mozilla-ai/otari/commit/127e0d259e21da355730ee5465a61c1c0edae189))
- **routing:** Hold an MCP-only tool-loop stream for its first chunk too in [#2732](https://github.com/mozilla-ai/otari/pull/2732) by [@daavoo](https://github.com/daavoo) ([`4361df5`](https://github.com/mozilla-ai/otari/commit/4361df5ef557718775f71c210bf519767a58ce23))


### Features

- **routing:** Store subagent routers with their token prices in [#2679](https://github.com/mozilla-ai/otari/pull/2679) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`c458118`](https://github.com/mozilla-ai/otari/commit/c4581187ca440bfdb66b05f94c2b0b94d8b8d9b1))
- **routing:** Recommend with the stored subagent router in [#2680](https://github.com/mozilla-ai/otari/pull/2680) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`61d08d2`](https://github.com/mozilla-ai/otari/commit/61d08d266007d24e001e3f08d31e113ce1cb53d2))
- **api:** Manage subagent routers at /routing/recommenders by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4f1c197`](https://github.com/mozilla-ai/otari/commit/4f1c1978c33862415a83c1196a22a758c2879311))
- **web:** Add the subagent router page by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`28d139a`](https://github.com/mozilla-ai/otari/commit/28d139a91be0580305d61e9bd30c65862a5b61fc))
- **routing:** Allow a subagent router with both prices at zero by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`193e40e`](https://github.com/mozilla-ai/otari/commit/193e40e07d31f03d833bb156092e5b0d53956a78))
- **web:** Allow a free subagent router in the router form by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`19ebefe`](https://github.com/mozilla-ai/otari/commit/19ebefee5212135b2d70863f191b90dc573c7690))
- **web:** Stop offering the config.yml model on the subagent router page by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`f6f8858`](https://github.com/mozilla-ai/otari/commit/f6f8858e8810d281c67db575c06c5cca13e940f7))
- **BREAKING:** **routing:** Set the subagent router only in the dashboard by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`08e836e`](https://github.com/mozilla-ai/otari/commit/08e836ee533d993242af47f20a5aa97c1d9911ca))
- **feedback:** Let a person share their email so the team can reply in [#2716](https://github.com/mozilla-ai/otari/pull/2716) by [@jigjigjig](https://github.com/jigjigjig) ([`8b4bb06`](https://github.com/mozilla-ai/otari/commit/8b4bb06d4fcedac1644a5182228052e547724527))
- **keys:** Let an organization create its own service keys in [#2735](https://github.com/mozilla-ai/otari/pull/2735) by [@daavoo](https://github.com/daavoo) ([`51dd9de`](https://github.com/mozilla-ai/otari/commit/51dd9de80877ad02abde76c70d96d6ada61af6da))



### New Contributors

- [@mukeshkbj](https://github.com/mukeshkbj) made their first contribution in [#2720](https://github.com/mozilla-ai/otari/pull/2720)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.34.0...v0.35.0
## [0.34.0](https://github.com/mozilla-ai/otari/releases/tag/v0.34.0) - 2026-10-29



### Bug Fixes

- **tools:** Apply the stored search tools at startup only once their read has committed in [#2672](https://github.com/mozilla-ai/otari/pull/2672) by [@aittalam](https://github.com/aittalam) ([`db39c11`](https://github.com/mozilla-ai/otari/commit/db39c11f0d1300fa6a98bf0372645103999eafae))
- **routing:** Name only the chosen model in a recommendation's reason in [#2678](https://github.com/mozilla-ai/otari/pull/2678) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`1270e49`](https://github.com/mozilla-ai/otari/commit/1270e49a3c238f8fe2ea46867de2a10c920f35eb))


### Features

- **BREAKING:** **traces:** Keep session content private, sealed with OTARI_SECRET_KEY or AWS KMS in [#2614](https://github.com/mozilla-ai/otari/pull/2614) by [@agpituk](https://github.com/agpituk) ([`a67d37c`](https://github.com/mozilla-ai/otari/commit/a67d37c1af09ed1db128cdc60924a63ee11caaeb))
- **traces:** Filter sessions by model in [#2615](https://github.com/mozilla-ai/otari/pull/2615) by [@agpituk](https://github.com/agpituk) ([`3ed479f`](https://github.com/mozilla-ai/otari/commit/3ed479f33050446055f50b07e6a4bd59c9e8c815))
- **web:** Fold Usage, Activity and Sessions into the Overview in [#2616](https://github.com/mozilla-ai/otari/pull/2616) by [@agpituk](https://github.com/agpituk) ([`154b9ac`](https://github.com/mozilla-ai/otari/commit/154b9ac11ef6a25817d6e815e28dd0af4af4549f))
- **BREAKING:** **models:** List each model once in GET /api/v1/models and let Otari pick the provider in [#2645](https://github.com/mozilla-ai/otari/pull/2645) by [@tbille](https://github.com/tbille) ([`ac4bb58`](https://github.com/mozilla-ai/otari/commit/ac4bb589c05d928ad9c0746b5edcf9d2081a364d))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.33.0...v0.34.0
## [0.33.0](https://github.com/mozilla-ai/otari/releases/tag/v0.33.0) - 2026-10-27



### Bug Fixes

- **BREAKING:** **tools:** Hold an organization's search and fetch endpoint to public addresses in [#2590](https://github.com/mozilla-ai/otari/pull/2590) by [@daavoo](https://github.com/daavoo) ([`8cceb42`](https://github.com/mozilla-ai/otari/commit/8cceb42cbfe18a13e350a35aa2ed713da93fc138))
- **release:** Create the tag when it does not exist yet in [#2594](https://github.com/mozilla-ai/otari/pull/2594) by [@tbille](https://github.com/tbille) ([`5174b37`](https://github.com/mozilla-ai/otari/commit/5174b374aded504273caaf5183248005ec3652cc))
- **inference:** Scope a caller's end-user tag to their own identifier in [#2592](https://github.com/mozilla-ai/otari/pull/2592) by [@daavoo](https://github.com/daavoo) ([`1e1ed6f`](https://github.com/mozilla-ai/otari/commit/1e1ed6f2fe3e2f23b2385f617bdc10641718061f))
- **auth:** Ignore workspace and service account ids in the token exchange in [#2600](https://github.com/mozilla-ai/otari/pull/2600) by [@daavoo](https://github.com/daavoo) ([`fc32f67`](https://github.com/mozilla-ai/otari/commit/fc32f670caa7350d7d2a9c0120253e1f49855fb6))
- **web:** Keep the caret in place when editing a search mid-text in [#2599](https://github.com/mozilla-ai/otari/pull/2599) by [@jigjigjig](https://github.com/jigjigjig) ([`6f5d6ed`](https://github.com/mozilla-ai/otari/commit/6f5d6ed12ae6d35ee2ca6069886cbb208287c57d))
- **web:** Let the model selector in the Use this model drawer be copied in [#2596](https://github.com/mozilla-ai/otari/pull/2596) by [@jigjigjig](https://github.com/jigjigjig) ([`0522228`](https://github.com/mozilla-ai/otari/commit/05222284a94472ba24bd80b607a1a24698821e8d))
- **web:** Keep the model catalog's search and filters when going back in [#2597](https://github.com/mozilla-ai/otari/pull/2597) by [@jigjigjig](https://github.com/jigjigjig) ([`cc6c503`](https://github.com/mozilla-ai/otari/commit/cc6c50308a3fac1bf028f1b0fee1435ecbc20bdd))
- **web:** Keep the sidebar's band padding in Safari in [#2598](https://github.com/mozilla-ai/otari/pull/2598) by [@jigjigjig](https://github.com/jigjigjig) ([`3949b0e`](https://github.com/mozilla-ai/otari/commit/3949b0ed60320a6ca9d164a7786ffc3de13f33b9))
- **logging:** Mask key- tokens, mixed-case prefixless keys, and uvicorn's own log lines in [#2608](https://github.com/mozilla-ai/otari/pull/2608) by [@daavoo](https://github.com/daavoo) ([`f1b9ad3`](https://github.com/mozilla-ai/otari/commit/f1b9ad307a4377d8c2a343010c20b7c83aa254db))
- **billing:** Charge gateway tools by whose account runs them in [#2602](https://github.com/mozilla-ai/otari/pull/2602) by [@daavoo](https://github.com/daavoo) ([`910de2b`](https://github.com/mozilla-ai/otari/commit/910de2b6b3bcb68627611f810c1a27dfff469492))
- **providers:** Reject reserved names for hosted providers in [#2620](https://github.com/mozilla-ai/otari/pull/2620) by [@tbille](https://github.com/tbille) ([`8280637`](https://github.com/mozilla-ai/otari/commit/8280637bfe575aa140b11f71303a40f966f8980b))
- **config:** Say an empty OTARI_SECRET_KEY reads as unset and name gen-secret-key in [#2621](https://github.com/mozilla-ai/otari/pull/2621) by [@tbille](https://github.com/tbille) ([`149cb51`](https://github.com/mozilla-ai/otari/commit/149cb51773dbb8a82033f60201cd97248e359b05))
- **pricing:** Log a warning when require_pricing refuses a request in [#2623](https://github.com/mozilla-ai/otari/pull/2623) by [@tbille](https://github.com/tbille) ([`d45913b`](https://github.com/mozilla-ai/otari/commit/d45913be27dbeb1492a6c9c66849a6809eb9e008))
- **logging:** Stop masking an access log line that ends in api_token in [#2626](https://github.com/mozilla-ai/otari/pull/2626) by [@tbille](https://github.com/tbille) ([`cd73677`](https://github.com/mozilla-ai/otari/commit/cd73677cf8a2e352602a59d8db4919ab1b6c73f0))
- **config:** Warn about unknown config keys and undiscovered declared models in [#2622](https://github.com/mozilla-ai/otari/pull/2622) by [@tbille](https://github.com/tbille) ([`481678b`](https://github.com/mozilla-ai/otari/commit/481678b8ed1f8043a56fc04b1cb7763ecf5f0d6d))
- **responses:** Type the raw event dicts an upstream Otari streams in [#2624](https://github.com/mozilla-ai/otari/pull/2624) by [@tbille](https://github.com/tbille) ([`71ddc48`](https://github.com/mozilla-ai/otari/commit/71ddc48f8a1b10d54c821f0ef55b7e4f74dd173f))
- **files:** Start without a provider account pepper, with provider copies off in [#2627](https://github.com/mozilla-ai/otari/pull/2627) by [@tbille](https://github.com/tbille) ([`dfaee5b`](https://github.com/mozilla-ai/otari/commit/dfaee5b7f9ad64eb70dce432d90715e0d77afb7b))
- **deps:** Override the packaging cap pinning virtualenv in [#2613](https://github.com/mozilla-ai/otari/pull/2613) by [@peteski22](https://github.com/peteski22) ([`18ec9a4`](https://github.com/mozilla-ai/otari/commit/18ec9a49ece2a17d6193ec2c64c258482bbbde83))
- **pricing:** Bill a 1-hour cache write on chat completions at its own rate in [#2636](https://github.com/mozilla-ai/otari/pull/2636) by [@daavoo](https://github.com/daavoo) ([`118aa1f`](https://github.com/mozilla-ai/otari/commit/118aa1f63b25dce15fa432b3493066c95dd0dcc6))
- **keys:** Require the stored credential again to move a key to another api_base in [#2637](https://github.com/mozilla-ai/otari/pull/2637) by [@daavoo](https://github.com/daavoo) ([`b28d6b1`](https://github.com/mozilla-ai/otari/commit/b28d6b19f98734090048a29ead1ffdf1b6620eeb))
- **hooks:** Cap the guardrail versions a workspace keeps in [#2643](https://github.com/mozilla-ai/otari/pull/2643) by [@daavoo](https://github.com/daavoo) ([`4c3e8a7`](https://github.com/mozilla-ai/otari/commit/4c3e8a72821de8428dc8b110768e65d4e0085d88))
- **routing:** Fall back across a catalog id's hosted offerings by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`6929c0e`](https://github.com/mozilla-ai/otari/commit/6929c0ebb06b358b56c42ac0a2535acb729d7726))
- **keys:** Make viewers read-only on keys and the Playground in [#2650](https://github.com/mozilla-ai/otari/pull/2650) by [@daavoo](https://github.com/daavoo) ([`8c6b34b`](https://github.com/mozilla-ai/otari/commit/8c6b34b9199ecddbbf14c0d900e5241d9fd5408c))
- **keys:** Serialize key writes with every membership change that switches keys off in [#2659](https://github.com/mozilla-ai/otari/pull/2659) by [@daavoo](https://github.com/daavoo) ([`95a8118`](https://github.com/mozilla-ai/otari/commit/95a8118405703701b387c4e88e4f33762cce5dcf))


### Features

- **metrics:** Report each upstream attempt and every coded refusal in [#2420](https://github.com/mozilla-ai/otari/pull/2420) by [@daavoo](https://github.com/daavoo) ([`b729f72`](https://github.com/mozilla-ai/otari/commit/b729f727ae48fb299ed21983a539c4938246fb9f))
- **gemini:** Gemini parity for gateway-routed agents in [#1587](https://github.com/mozilla-ai/otari/pull/1587) by [@daavoo](https://github.com/daavoo) ([`433e379`](https://github.com/mozilla-ai/otari/commit/433e379c1b79409d6c0cebceedd673df4bc87d41))
- **traces:** Make a coding agent's session readable enough to debug in [#2478](https://github.com/mozilla-ai/otari/pull/2478) by [@agpituk](https://github.com/agpituk) ([`d6432bc`](https://github.com/mozilla-ai/otari/commit/d6432bc2bd6c13955fc5b7cbdb706d7139806cd4))
- **traces:** Chart the sessions active over time, in buckets a session can fill in [#2479](https://github.com/mozilla-ai/otari/pull/2479) by [@agpituk](https://github.com/agpituk) ([`f42772c`](https://github.com/mozilla-ai/otari/commit/f42772cbd5797f84c0e7385a8acc0d15bbf8ac33))
- **traces:** Price a coding agent's session, its turns and its tool calls in [#2481](https://github.com/mozilla-ai/otari/pull/2481) by [@agpituk](https://github.com/agpituk) ([`90ee9f2`](https://github.com/mozilla-ai/otari/commit/90ee9f2d28c1af4290ad94017ea55c3c32151b80))
- **rate-limits:** Count a rule per budget, and report a limit without enforcing it in [#2421](https://github.com/mozilla-ai/otari/pull/2421) by [@daavoo](https://github.com/daavoo) ([`796344e`](https://github.com/mozilla-ai/otari/commit/796344e2b6b9abbe9833da44371b6a70fb6bddf5))
- **chat:** Let a provider instance accept named extra request fields in [#2459](https://github.com/mozilla-ai/otari/pull/2459) by [@daavoo](https://github.com/daavoo) ([`daf77ae`](https://github.com/mozilla-ai/otari/commit/daf77aebc4c1599514060db4a9823b066b7adf2d))
- **BREAKING:** **hosted-providers:** One catalog update for prices and model lists in [#2528](https://github.com/mozilla-ai/otari/pull/2528) by [@daavoo](https://github.com/daavoo) ([`830b420`](https://github.com/mozilla-ai/otari/commit/830b42000eae9798b5594d26a7ccc145b1062222))
- **inference:** Look up the country a request comes from by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`3a2af83`](https://github.com/mozilla-ai/otari/commit/3a2af83cd760c93634d3b3dd72c8094c89d0411a))
- **routing:** Skip providers a request's country may not reach by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`71ec162`](https://github.com/mozilla-ai/otari/commit/71ec1627d1a90c62965507d8fde9bb1f189853d5))
- **files:** Keep the image describe call within the country gate by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`aeaa663`](https://github.com/mozilla-ai/otari/commit/aeaa663bc48f14803cf9b492ce07f72001c9a5c7))
- **inference:** Apply the country gate to the other provider routes by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`3e20661`](https://github.com/mozilla-ai/otari/commit/3e206616fe0f3a992399b8acf200e1672f231058))
- **providers:** Store the countries a hosted provider serves by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`0eb5bb3`](https://github.com/mozilla-ai/otari/commit/0eb5bb3e4c75a6ff77e77df0baff475d61b243e5))
- **providers:** Refuse a request a hosted provider's countries leave out by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`602feef`](https://github.com/mozilla-ai/otari/commit/602feef7009e6f1fa512798308a7eb6de2b78722))
- **batches:** Hold a batch's later calls to the countries its provider serves by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`93cb050`](https://github.com/mozilla-ai/otari/commit/93cb0500372588bab2663a129a241d3a6c34ebf3))
- **web:** Set the countries a hosted provider serves by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`cffcc48`](https://github.com/mozilla-ai/otari/commit/cffcc488dbedb68adb2110e8dff3cdca3d4b859a))
- **web:** Load a hosted provider's countries from a JSON file by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`39e8569`](https://github.com/mozilla-ai/otari/commit/39e8569a128edcd16e2aeb7c3183ccf7492376ef))
- **inference:** Upload the country file to the database by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`0b8d780`](https://github.com/mozilla-ai/otari/commit/0b8d780ecc7d0455221d2a06a3e669e13f8c97b2))
- **inference:** Look the client up in the stored country file by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`f9ae2f7`](https://github.com/mozilla-ai/otari/commit/f9ae2f700ae3d39f574e9bf30f4a85a63b3feec0))
- **web:** Upload the country file from the settings page by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`6b117d0`](https://github.com/mozilla-ai/otari/commit/6b117d0a025c9e8af20acca5d3ad03f94201671b))
- **dashboard:** Manage search and fetch tools on the Web search page in [#2638](https://github.com/mozilla-ai/otari/pull/2638) by [@aittalam](https://github.com/aittalam) ([`875c898`](https://github.com/mozilla-ai/otari/commit/875c89803bb23619b51cf4e1558a081fd6bbd6fd))
- **traces:** Show what fills a model request's context window in [#2618](https://github.com/mozilla-ai/otari/pull/2618) by [@jigjigjig](https://github.com/jigjigjig) ([`519713b`](https://github.com/mozilla-ai/otari/commit/519713bb2fc2c3624bb97771b3c56539fdca7e45))
- **web:** Animate the turns a live session adds into its trace tree in [#2652](https://github.com/mozilla-ai/otari/pull/2652) by [@jigjigjig](https://github.com/jigjigjig) ([`5dc1bca`](https://github.com/mozilla-ai/otari/commit/5dc1bcaf9530219dc8c8645925e1930cc0be9a8b))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.32.0...v0.33.0
## [0.32.0](https://github.com/mozilla-ai/otari/releases/tag/v0.32.0) - 2026-10-23



### Bug Fixes

- **dashboard:** Aim request snippets at the deployment the dashboard reaches in [#2542](https://github.com/mozilla-ai/otari/pull/2542) by [@tbille](https://github.com/tbille) ([`c62bfde`](https://github.com/mozilla-ai/otari/commit/c62bfde88a5514b2b5e976b846b1ab8ad2fb91af))
- **web:** Keep the no-organization answer across a context refetch in [#2546](https://github.com/mozilla-ai/otari/pull/2546) by [@tbille](https://github.com/tbille) ([`19e5670`](https://github.com/mozilla-ai/otari/commit/19e567065f07312d940e6c407e733f3fa4b1dc3b))
- **chat:** Omit null fields from chat completion responses in [#2537](https://github.com/mozilla-ai/otari/pull/2537) by [@jigjigjig](https://github.com/jigjigjig) ([`cb9e5f4`](https://github.com/mozilla-ai/otari/commit/cb9e5f424d5eb98cda2a2808ce94912d55c8e6a5))
- **files:** Keep S3 storage failures inside the OSError contract in [#2321](https://github.com/mozilla-ai/otari/pull/2321) by [@champ18ion](https://github.com/champ18ion) ([`cbe18bc`](https://github.com/mozilla-ai/otari/commit/cbe18bcc18b3db722d738b53cda8f648143d452a))
- **tenancy:** Tell add_member's integrity violations apart in [#1965](https://github.com/mozilla-ai/otari/pull/1965) by [@BruceWayne733](https://github.com/BruceWayne733) ([`35a0099`](https://github.com/mozilla-ai/otari/commit/35a009961762c6ae657d659b3da75ec74eaf25ad))
- Allow the OpenAI and Anthropic JS SDK headers through CORS in [#2559](https://github.com/mozilla-ai/otari/pull/2559) by [@daavoo](https://github.com/daavoo) ([`d4698f5`](https://github.com/mozilla-ai/otari/commit/d4698f55d5b8cbcfcbd86d0aafb987cc07f77c84))
- **catalog:** List a hosted provider's switched-on models even when unpriced in [#2558](https://github.com/mozilla-ai/otari/pull/2558) by [@tbille](https://github.com/tbille) ([`4fc42a4`](https://github.com/mozilla-ai/otari/commit/4fc42a431c90defbde18bb86ede4935f37ee987b))
- **docker:** Require pip 26.2.2 in the runtime image in [#2566](https://github.com/mozilla-ai/otari/pull/2566) by [@daavoo](https://github.com/daavoo) ([`7dec495`](https://github.com/mozilla-ai/otari/commit/7dec495bd75dfd43ad6a3e02df8b79f6736ea1b2))
- **migrations:** Chain trace guardrail definitions after safety_identifier instead of branching in [#2570](https://github.com/mozilla-ai/otari/pull/2570) by [@daavoo](https://github.com/daavoo) ([`c76a706`](https://github.com/mozilla-ai/otari/commit/c76a706c9a053ac28df30a093b5d4e22a16311ed))
- **passthrough:** Redact provider errors before storing them on the usage row in [#2574](https://github.com/mozilla-ai/otari/pull/2574) by [@daavoo](https://github.com/daavoo) ([`fa7d040`](https://github.com/mozilla-ai/otari/commit/fa7d0402d365312f8541c804801e58eb14471f27))
- **logging:** Mask credentials in every gateway log line in [#2575](https://github.com/mozilla-ai/otari/pull/2575) by [@daavoo](https://github.com/daavoo) ([`43426f1`](https://github.com/mozilla-ai/otari/commit/43426f1af8e5a32500fb894fc35cc8c55adf26da))


### Features

- **BREAKING:** **tools:** Organization search and fetch keys on library providers in [#2540](https://github.com/mozilla-ai/otari/pull/2540) by [@aittalam](https://github.com/aittalam) ([`3c04483`](https://github.com/mozilla-ai/otari/commit/3c044838d9901fd284a0c735106673620f180d62))
- **BREAKING:** Bye b-hybrid in [#2447](https://github.com/mozilla-ai/otari/pull/2447) by [@daavoo](https://github.com/daavoo) ([`5061e38`](https://github.com/mozilla-ai/otari/commit/5061e3835bd57f0a5b8e0f7b42da1ac8d0b40a53))
- **dashboard:** Price web search and code execution on deployment pages in [#2544](https://github.com/mozilla-ai/otari/pull/2544) by [@tbille](https://github.com/tbille) ([`95437c4`](https://github.com/mozilla-ai/otari/commit/95437c47da4a01ad4169ee42944656ebdc3f64cc))
- **BREAKING:** **search:** Give search tools an access list of their own, allowed_tools in [#2461](https://github.com/mozilla-ai/otari/pull/2461) by [@aittalam](https://github.com/aittalam) ([`6d65026`](https://github.com/mozilla-ai/otari/commit/6d650265ec2b6644cda4ea7ed529be4d53b8badc))
- **any-search,any-fetch:** Add the DeepSeek search and fetch adapters in [#2425](https://github.com/mozilla-ai/otari/pull/2425) by [@daavoo](https://github.com/daavoo) ([`b8e4f4e`](https://github.com/mozilla-ai/otari/commit/b8e4f4e1273a2b3763d34aac2aa6a6014187c6de))
- **inference:** Use the caller's safety_identifier as the end-user tag in [#2552](https://github.com/mozilla-ai/otari/pull/2552) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`e83e685`](https://github.com/mozilla-ai/otari/commit/e83e68586200b2459a58055bd8ec89053aaa7470))
- **inference:** Send OpenAI chat completions a safety_identifier in [#2553](https://github.com/mozilla-ai/otari/pull/2553) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`6bedb7d`](https://github.com/mozilla-ai/otari/commit/6bedb7d08ca8d99bf47d804f52ac67fb44c7b49f))
- **BREAKING:** **inference:** Remove the provider_user_identifier_enabled switch in [#2554](https://github.com/mozilla-ai/otari/pull/2554) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`d2bc9f4`](https://github.com/mozilla-ai/otari/commit/d2bc9f45a53e54c39bd47f8879dc248a2c9331cb))
- **files:** Carry the end-user identifier into the image describe call in [#2555](https://github.com/mozilla-ai/otari/pull/2555) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`9af4ddc`](https://github.com/mozilla-ai/otari/commit/9af4ddcd3dfc5de7ab834240143bfae7df5b5db9))
- **dashboard:** Link the community Discord from the dashboard in [#2565](https://github.com/mozilla-ai/otari/pull/2565) by [@tbille](https://github.com/tbille) ([`62dcc8d`](https://github.com/mozilla-ai/otari/commit/62dcc8d180d52ba797d54fe8fface9b17b152a96))
- **traces:** Read Claude Code's own spans into a session's turns and tools in [#2480](https://github.com/mozilla-ai/otari/pull/2480) by [@agpituk](https://github.com/agpituk) ([`8acc5ad`](https://github.com/mozilla-ai/otari/commit/8acc5adda022c711f815396d65a9156ebea75efe))
- **usage:** Add a safety_identifier column to usage rows by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`bc94da9`](https://github.com/mozilla-ai/otari/commit/bc94da917649da56b5ffdf316f58d7f77ad65171))
- **usage:** Store the end-user identifier on each usage row by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`58e0111`](https://github.com/mozilla-ai/otari/commit/58e011104a127edd76b51c577106e422eca7044c))
- **hook:** Put each guardrail check an agent's hook makes on its Otari session in [#2477](https://github.com/mozilla-ai/otari/pull/2477) by [@agpituk](https://github.com/agpituk) ([`c55f51e`](https://github.com/mozilla-ai/otari/commit/c55f51ee570cbad68e7f0d4cdd43c3d9d300a050))
- **models:** List each model's name, tool support and modalities in [#2560](https://github.com/mozilla-ai/otari/pull/2560) by [@daavoo](https://github.com/daavoo) ([`fad8c39`](https://github.com/mozilla-ai/otari/commit/fad8c39b252727d5da75ac5359196834e7842173))
- **auth:** Let members give their own keys federation rules in [#2567](https://github.com/mozilla-ai/otari/pull/2567) by [@daavoo](https://github.com/daavoo) ([`3694aee`](https://github.com/mozilla-ai/otari/commit/3694aee37402a24de5be62b6c4eaec1cd4734c8c))
- **api:** Split a response's duration into Otari's time and the provider's in Server-Timing in [#2417](https://github.com/mozilla-ai/otari/pull/2417) by [@daavoo](https://github.com/daavoo) ([`53af6ca`](https://github.com/mozilla-ai/otari/commit/53af6ca5a3460124a0ba7cf0bb04a04b1816aa2f))
- **tools:** Store the E2B sandbox key so rotating it needs no redeploy in [#2573](https://github.com/mozilla-ai/otari/pull/2573) by [@daavoo](https://github.com/daavoo) ([`bd0ede2`](https://github.com/mozilla-ai/otari/commit/bd0ede27f96e363e513eddaa3ba3767a07b6f155))
- **pricing:** Price a call in plain USD with price_per_request in [#2418](https://github.com/mozilla-ai/otari/pull/2418) by [@daavoo](https://github.com/daavoo) ([`8bb22e7`](https://github.com/mozilla-ai/otari/commit/8bb22e7a50ab688363c749a645771cde0f8e75b9))



### New Contributors

- [@BruceWayne733](https://github.com/BruceWayne733) made their first contribution in [#1965](https://github.com/mozilla-ai/otari/pull/1965)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.31.1...v0.32.0
## [0.31.1](https://github.com/mozilla-ai/otari/releases/tag/v0.31.1) - 2026-10-21



### Bug Fixes

- **passthrough:** Send the request id and record it on the usage rows, as completions do in [#2539](https://github.com/mozilla-ai/otari/pull/2539) by [@daavoo](https://github.com/daavoo) ([`2d13731`](https://github.com/mozilla-ai/otari/commit/2d1373162de028af71f4fb67b2bcbd905159cc3a))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.31.0...v0.31.1
## [0.31.0](https://github.com/mozilla-ai/otari/releases/tag/v0.31.0) - 2026-10-21



### Bug Fixes

- **oauth:** Hold the flow cookie to an ASCII allowlist in [#2501](https://github.com/mozilla-ai/otari/pull/2501) by [@peteski22](https://github.com/peteski22) ([`543261d`](https://github.com/mozilla-ai/otari/commit/543261d11f186355ea66a63d8cd73063b53b08d6))
- **dashboard:** Open docs.otari.ai from Documentation links, and drop the bundled guide in [#2485](https://github.com/mozilla-ai/otari/pull/2485) by [@daavoo](https://github.com/daavoo) ([`5bf7a42`](https://github.com/mozilla-ai/otari/commit/5bf7a42d5c5f3c95bdaae9bbf6d8491f114d6196))
- **providers:** Pass a timeout on non-streaming provider calls in [#2065](https://github.com/mozilla-ai/otari/pull/2065) by [@hasangzl](https://github.com/hasangzl) ([`74e1b04`](https://github.com/mozilla-ai/otari/commit/74e1b04c1d7c8cf3c0eecde93f9f339e37ae164e))
- **dashboard:** Plain tool captions and a pinned mark for mostly pinned models in [#2399](https://github.com/mozilla-ai/otari/pull/2399) by [@hasangzl](https://github.com/hasangzl) ([`e89e391`](https://github.com/mozilla-ai/otari/commit/e89e3918161215996128cb20a17a887e72be513e))
- **dashboard:** Pick up a new build automatically in [#2393](https://github.com/mozilla-ai/otari/pull/2393) by [@hasangzl](https://github.com/hasangzl) ([`e6226a5`](https://github.com/mozilla-ai/otari/commit/e6226a5cdd42945a29c36e6327afa5394241734e))
- **tests:** Define the derivation fixtures as classes so mypy passes in [#2504](https://github.com/mozilla-ai/otari/pull/2504) by [@peteski22](https://github.com/peteski22) ([`365ca9c`](https://github.com/mozilla-ai/otari/commit/365ca9ca8257db58adf9df059bb3c4db86b4d1dd))
- **migrations:** Chain max_end_users after pricing kind so Alembic has one head in [#2513](https://github.com/mozilla-ai/otari/pull/2513) by [@daavoo](https://github.com/daavoo) ([`c45c3d1`](https://github.com/mozilla-ai/otari/commit/c45c3d12dae28cf81d88f8cd85b53f020892b207))
- **hosted-providers:** Serve an unpriced model once a refresh prices it in [#2470](https://github.com/mozilla-ai/otari/pull/2470) by [@daavoo](https://github.com/daavoo) ([`7f03bd2`](https://github.com/mozilla-ai/otari/commit/7f03bd29cdbf9919517d63c5b9e68e286adcf88a))
- **migrations:** Rejoin the max_end_users and pricing kind heads in [#2514](https://github.com/mozilla-ai/otari/pull/2514) by [@daavoo](https://github.com/daavoo) ([`61ca2e7`](https://github.com/mozilla-ai/otari/commit/61ca2e7736cb5a0518d293f68216df5a0ab3f90f))
- **migrations:** Chain the hosted-models switch after max_end_users instead of joining heads in [#2517](https://github.com/mozilla-ai/otari/pull/2517) by [@daavoo](https://github.com/daavoo) ([`2ce539d`](https://github.com/mozilla-ai/otari/commit/2ce539d9836e030ff912f938756ab7a901074a08))
- **BREAKING:** **messages:** Answer every Messages error in Anthropic's envelope in [#2505](https://github.com/mozilla-ai/otari/pull/2505) by [@hasangzl](https://github.com/hasangzl) ([`b5a3e56`](https://github.com/mozilla-ai/otari/commit/b5a3e56aabc668863a397dc95807a10b8bef0e83))
- **dashboard:** Trim pricing provenance from the model catalog pages in [#2518](https://github.com/mozilla-ai/otari/pull/2518) by [@tbille](https://github.com/tbille) ([`5ce3fde`](https://github.com/mozilla-ai/otari/commit/5ce3fde7983cbfa83f2280b14fecaae6f4868fc3))
- **dashboard:** Let a page scroll clear of a control fixed to the corner in [#2526](https://github.com/mozilla-ai/otari/pull/2526) by [@tbille](https://github.com/tbille) ([`6a8205d`](https://github.com/mozilla-ai/otari/commit/6a8205d55ca0875c1cd4915a3fff8a4f15a97234))
- **health-checks:** Redact probe errors with the shared upstream redactor in [#2524](https://github.com/mozilla-ai/otari/pull/2524) by [@claude[bot]](https://github.com/claude[bot]) ([`0f8fac1`](https://github.com/mozilla-ai/otari/commit/0f8fac1921ef64d9f0fe4d787ca7604ff31bdc0b))


### Features

- **traces:** Search sessions by any part of their id, name, agent or user in [#2472](https://github.com/mozilla-ai/otari/pull/2472) by [@jigjigjig](https://github.com/jigjigjig) ([`f78c17e`](https://github.com/mozilla-ai/otari/commit/f78c17e9e926ba0b1b1e1ff7adbe48fdc6dce914))
- **mcp:** Check stored MCP servers on save and show their health in [#2396](https://github.com/mozilla-ai/otari/pull/2396) by [@hasangzl](https://github.com/hasangzl) ([`c1147cc`](https://github.com/mozilla-ai/otari/commit/c1147cc4714bc8b964606609d4d144e951cb0431))
- **api:** Answer /v1/* with a 404 pointing to /api/v1 in [#2063](https://github.com/mozilla-ai/otari/pull/2063) by [@hasangzl](https://github.com/hasangzl) ([`024cba8`](https://github.com/mozilla-ai/otari/commit/024cba8eada7de6037257ae886d110fbb265066a))
- **pricing:** Give search and fetch tool prices a kind of their own in [#2460](https://github.com/mozilla-ai/otari/pull/2460) by [@aittalam](https://github.com/aittalam) ([`6de55f8`](https://github.com/mozilla-ai/otari/commit/6de55f802956cf560cff96b2b236627af6ec892a))
- **end-users:** Cap how many end users a service key may have in [#2416](https://github.com/mozilla-ai/otari/pull/2416) by [@daavoo](https://github.com/daavoo) ([`51e265a`](https://github.com/mozilla-ai/otari/commit/51e265af741df34726354522c3e930593bdab4b5))
- **tools:** Gate in-loop web tools on the price that settles them in [#2512](https://github.com/mozilla-ai/otari/pull/2512) by [@aittalam](https://github.com/aittalam) ([`ac172ab`](https://github.com/mozilla-ai/otari/commit/ac172ab7b198818053906d683de48086a5a19c61))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.30.1...v0.31.0
## [0.30.1](https://github.com/mozilla-ai/otari/releases/tag/v0.30.1) - 2026-10-20



### Bug Fixes

- **dashboard:** Highlight a picked span at once in the trace panel in [#2476](https://github.com/mozilla-ai/otari/pull/2476) by [@jigjigjig](https://github.com/jigjigjig) ([`31ab233`](https://github.com/mozilla-ai/otari/commit/31ab2330cd36b3fe8d5f18396b1a02d3b7d85934))
- **health-checks:** Offer the Health page on hosted deployments in [#2491](https://github.com/mozilla-ai/otari/pull/2491) by [@tbille](https://github.com/tbille) ([`a608e09`](https://github.com/mozilla-ai/otari/commit/a608e09e4b2299887622deca526adec0ac9942d5))


### Features

- **traces:** Sort the Sessions list by clicking a column header in [#2473](https://github.com/mozilla-ai/otari/pull/2473) by [@jigjigjig](https://github.com/jigjigjig) ([`172038f`](https://github.com/mozilla-ai/otari/commit/172038f7d1d59d5f597445717058a14630fa73cc))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.30.0...v0.30.1
## [0.30.0](https://github.com/mozilla-ai/otari/releases/tag/v0.30.0) - 2026-10-20



### Bug Fixes

- **tools:** Answer on the tool loop's last round instead of failing in [#2441](https://github.com/mozilla-ai/otari/pull/2441) by [@daavoo](https://github.com/daavoo) ([`35905f0`](https://github.com/mozilla-ai/otari/commit/35905f084bec6de056152ddde8d14d3ecf80ba0c))
- **tools:** Replay a reasoning model's reasoning in the Responses tool loop in [#2445](https://github.com/mozilla-ai/otari/pull/2445) by [@daavoo](https://github.com/daavoo) ([`b7dc4ad`](https://github.com/mozilla-ai/otari/commit/b7dc4ad9d4bcf25e16b356fc5834763713650963))
- **usage:** Settle a stream the client hangs up on in [#2437](https://github.com/mozilla-ai/otari/pull/2437) by [@daavoo](https://github.com/daavoo) ([`763447d`](https://github.com/mozilla-ai/otari/commit/763447dadf8dc4233bd1fde028b1786004b6346d))
- **activity:** Keep every request on one line and fit the log to the page in [#2392](https://github.com/mozilla-ai/otari/pull/2392) by [@jigjigjig](https://github.com/jigjigjig) ([`93eb34e`](https://github.com/mozilla-ai/otari/commit/93eb34eb7ff92cc67e8be44f567cd92547518b0b))
- **streaming:** Settle and close a stream its client abandons in [#2377](https://github.com/mozilla-ai/otari/pull/2377) by [@jigjigjig](https://github.com/jigjigjig) ([`175d1a9`](https://github.com/mozilla-ai/otari/commit/175d1a9f9e011078ca041daabe9c50a38a5e7ca8))
- **pricing:** Bill a Claude model's 1h cache writes at twice the input rate in [#2378](https://github.com/mozilla-ai/otari/pull/2378) by [@jigjigjig](https://github.com/jigjigjig) ([`44b3c0c`](https://github.com/mozilla-ai/otari/commit/44b3c0c3ec2dddbc0bfd8591f85b4522ce29736c))
- **responses:** End a Responses stream cut before its terminal event in an error in [#2380](https://github.com/mozilla-ai/otari/pull/2380) by [@jigjigjig](https://github.com/jigjigjig) ([`97cda18`](https://github.com/mozilla-ai/otari/commit/97cda188a935d7ab39314b46bc9b0e39fe2e6bf5))
- **traces:** Read a Messages request's input under its trailing system messages in [#2381](https://github.com/mozilla-ai/otari/pull/2381) by [@jigjigjig](https://github.com/jigjigjig) ([`605193f`](https://github.com/mozilla-ai/otari/commit/605193fc24e372d40ba1df14fbad718398dbc50a))
- **api:** Answer a failed completion with its Otari-Request-ID in [#2383](https://github.com/mozilla-ai/otari/pull/2383) by [@jigjigjig](https://github.com/jigjigjig) ([`ea6f056`](https://github.com/mozilla-ai/otari/commit/ea6f0567e2bfb0938f4b00db5ba6be76194c628d))
- **traces:** Return a span's OTel trace and span ids from the read API in [#2384](https://github.com/mozilla-ai/otari/pull/2384) by [@jigjigjig](https://github.com/jigjigjig) ([`ef3005e`](https://github.com/mozilla-ai/otari/commit/ef3005e1e9e3537626160473e5a1c1b6aba17e23))
- **messages:** Forward output_config, the wire name Claude Code sends in [#2452](https://github.com/mozilla-ai/otari/pull/2452) by [@daavoo](https://github.com/daavoo) ([`d2a14f9`](https://github.com/mozilla-ai/otari/commit/d2a14f97f2105b91224e18b887bfb7d63567aae8))
- **usage:** Group spend by session by the session a request was traced into in [#2456](https://github.com/mozilla-ai/otari/pull/2456) by [@daavoo](https://github.com/daavoo) ([`30b3cff`](https://github.com/mozilla-ai/otari/commit/30b3cffdb62ef3a56639a88dd4195e634df8d88e))
- **traces:** Name a gateway step for its endpoint and keep finish_reasons in [#2385](https://github.com/mozilla-ai/otari/pull/2385) by [@jigjigjig](https://github.com/jigjigjig) ([`7b01c29`](https://github.com/mozilla-ai/otari/commit/7b01c2902ec49317ae0d60a8866c4940744b348b))
- **traces:** Stop counting tool errors as failed sessions in [#2455](https://github.com/mozilla-ai/otari/pull/2455) by [@daavoo](https://github.com/daavoo) ([`7f5f013`](https://github.com/mozilla-ai/otari/commit/7f5f01319edeede95ef7a78fc8b28ff7040d80ae))
- **web:** Stop dashboard pages panning sideways on a phone in [#2424](https://github.com/mozilla-ai/otari/pull/2424) by [@tomron](https://github.com/tomron) ([`046d14f`](https://github.com/mozilla-ai/otari/commit/046d14f195d11ee91cd39a5cb478229e0f804520))


### Features

- **providers:** Named and keyless hosted providers, with a migration in [#2432](https://github.com/mozilla-ai/otari/pull/2432) by [@tbille](https://github.com/tbille) ([`0150f2e`](https://github.com/mozilla-ai/otari/commit/0150f2ecd422ac167eceb4712525ab831da90c3b))
- **inference:** Dispatch named hosted providers in [#2433](https://github.com/mozilla-ai/otari/pull/2433) by [@tbille](https://github.com/tbille) ([`41d9fdb`](https://github.com/mozilla-ai/otari/commit/41d9fdb4082fc1bf2b4c6448c41d34e4f3d8d224))
- **dashboard:** Name, test and migrate hosted providers in [#2434](https://github.com/mozilla-ai/otari/pull/2434) by [@tbille](https://github.com/tbille) ([`193da29`](https://github.com/mozilla-ai/otari/commit/193da29c8e93ad70ec988d3a89aa87b844594267))
- **traces:** Group a Codex thread's requests into one session in [#2382](https://github.com/mozilla-ai/otari/pull/2382) by [@jigjigjig](https://github.com/jigjigjig) ([`a594033`](https://github.com/mozilla-ai/otari/commit/a59403374a8de9bd6ec34621f4a4491ba533f113))
- **api:** Name a provider's own failure on a completion's 5xx in [#2411](https://github.com/mozilla-ai/otari/pull/2411) by [@daavoo](https://github.com/daavoo) ([`b9ef363`](https://github.com/mozilla-ai/otari/commit/b9ef363c9c73fc698d7974d3de048fb7d468b59b))
- **end-users:** Let a service key delete its end users, one by id or a page by age in [#2413](https://github.com/mozilla-ai/otari/pull/2413) by [@daavoo](https://github.com/daavoo) ([`7584407`](https://github.com/mozilla-ai/otari/commit/758440712e8dcd530cbc92168b3f1fb46cfe4d11))
- **config:** Write a declared budget or key back only when config.yml changed it in [#2412](https://github.com/mozilla-ai/otari/pull/2412) by [@daavoo](https://github.com/daavoo) ([`d5f1b58`](https://github.com/mozilla-ai/otari/commit/d5f1b587456e439940ec514047188c50a49ac898))
- **health-checks:** Check every model on a schedule and email what changed in [#2426](https://github.com/mozilla-ai/otari/pull/2426) by [@agpituk](https://github.com/agpituk) ([`0f78d6e`](https://github.com/mozilla-ai/otari/commit/0f78d6e483918e90357742585066737f9c8e601b))
- **tools:** Run in-loop web search on search instances in [#2453](https://github.com/mozilla-ai/otari/pull/2453) by [@aittalam](https://github.com/aittalam) ([`e0c4282`](https://github.com/mozilla-ai/otari/commit/e0c428210b9b20ca1242dbd43acbbaf974b7e69a))
- **BREAKING:** **search:** Require pricing for direct searches in [#2451](https://github.com/mozilla-ai/otari/pull/2451) by [@aittalam](https://github.com/aittalam) ([`a455aa6`](https://github.com/mozilla-ai/otari/commit/a455aa64a974f42f27ff68f181079269e745a3b6))
- **traces:** Show cached input on agent traces in [#2326](https://github.com/mozilla-ai/otari/pull/2326) by [@jigjigjig](https://github.com/jigjigjig) ([`a47fe82`](https://github.com/mozilla-ai/otari/commit/a47fe821908f0fb82634826d5e270e2e6b120227))
- **traces:** Name a session by the id its client chose, and search by it in [#2454](https://github.com/mozilla-ai/otari/pull/2454) by [@daavoo](https://github.com/daavoo) ([`2c1e06b`](https://github.com/mozilla-ai/otari/commit/2c1e06b7b3632cc66da26d5524be1e1d07ef81c4))
- **providers:** Serve hosted providers on every path, and keep moved deployment providers serving in [#2466](https://github.com/mozilla-ai/otari/pull/2466) by [@tbille](https://github.com/tbille) ([`edbf8c2`](https://github.com/mozilla-ai/otari/commit/edbf8c2c6a06739be8a139d992b14f700ce668e1))
- **BREAKING:** **providers:** Remove the Deployment providers page and its store in [#2467](https://github.com/mozilla-ai/otari/pull/2467) by [@tbille](https://github.com/tbille) ([`1c1ddf3`](https://github.com/mozilla-ai/otari/commit/1c1ddf37873c82a8121f83255dd53972675712a2))
- **providers:** Copy config.yml providers onto hosted providers, and deprecate providers: in [#2469](https://github.com/mozilla-ai/otari/pull/2469) by [@tbille](https://github.com/tbille) ([`4ca9bbf`](https://github.com/mozilla-ai/otari/commit/4ca9bbf6bdad9ddca0cfb0baf6575083b2e3a8ec))


### Security

- **dashboard:** Patch seroval and source-map-js in the lockfile in [#2471](https://github.com/mozilla-ai/otari/pull/2471) by [@daavoo](https://github.com/daavoo) ([`22370d0`](https://github.com/mozilla-ai/otari/commit/22370d0a516d0ef336921a431a27b330f5e5be97))



### New Contributors

- [@ARenigma](https://github.com/ARenigma) made their first contribution in [#2303](https://github.com/mozilla-ai/otari/pull/2303)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.29.0...v0.30.0
## [0.29.0](https://github.com/mozilla-ai/otari/releases/tag/v0.29.0) - 2026-10-19



### Bug Fixes

- **auth:** Refuse a nonce mismatch as a failed sign-in, not an outage in [#2408](https://github.com/mozilla-ai/otari/pull/2408) by [@daavoo](https://github.com/daavoo) ([`b9ff5c3`](https://github.com/mozilla-ai/otari/commit/b9ff5c3cae21ec75cd9721e98eac972c22698421))
- **usage:** Bill the searches a provider runs itself in [#2414](https://github.com/mozilla-ai/otari/pull/2414) by [@daavoo](https://github.com/daavoo) ([`bec3a12`](https://github.com/mozilla-ai/otari/commit/bec3a120d8e2f9f531c0b453663a9c9928e2f44b))


### Features

- **messages:** Serve Messages requests through the Responses API on opt-in in [#2409](https://github.com/mozilla-ai/otari/pull/2409) by [@daavoo](https://github.com/daavoo) ([`69be470`](https://github.com/mozilla-ai/otari/commit/69be470c6b1f8d16d45784f08e63b0c4ed234051))
- **auth:** Authenticate a backend with a workload identity token in [#2354](https://github.com/mozilla-ai/otari/pull/2354) by [@daavoo](https://github.com/daavoo) ([`431450d`](https://github.com/mozilla-ai/otari/commit/431450d92bba822732bef6b4d6e98422c6ae8ffe))
- **tools:** Price tool calls by label with reported cost first in [#2398](https://github.com/mozilla-ai/otari/pull/2398) by [@aittalam](https://github.com/aittalam) ([`a002cb6`](https://github.com/mozilla-ai/otari/commit/a002cb6421f0f23c59deffa73b1c91e7810d36fc))
- **providers:** Refuse managed models clearly where managed credentials are not served in [#2410](https://github.com/mozilla-ai/otari/pull/2410) by [@daavoo](https://github.com/daavoo) ([`b50e388`](https://github.com/mozilla-ai/otari/commit/b50e388fe228c9d607b67b75d49ed5264ca1a003))
- **tools:** Route web fetch through any-fetch on fetch instances in [#2422](https://github.com/mozilla-ai/otari/pull/2422) by [@aittalam](https://github.com/aittalam) ([`d53e2bb`](https://github.com/mozilla-ai/otari/commit/d53e2bb2f87455b48edd0388867c58001618006a))
- **tools:** Leave web search with DeepSeek where it runs it, on any-llm 1.37.1 in [#2438](https://github.com/mozilla-ai/otari/pull/2438) by [@daavoo](https://github.com/daavoo) ([`4420d69`](https://github.com/mozilla-ai/otari/commit/4420d69ee9647323d210d6c1558eada11ca746b3))
- **dashboard:** Publish organization usage on standalone deployments in [#2439](https://github.com/mozilla-ai/otari/pull/2439) by [@daavoo](https://github.com/daavoo) ([`84b6a29`](https://github.com/mozilla-ai/otari/commit/84b6a2914e270a57e9880fa08a31c8a5016ca8c5))



### New Contributors

- [@tomron](https://github.com/tomron) made their first contribution in [#2423](https://github.com/mozilla-ai/otari/pull/2423)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.28.0...v0.29.0
## [0.28.0](https://github.com/mozilla-ai/otari/releases/tag/v0.28.0) - 2026-10-16



### Bug Fixes

- **messages:** Drop context_management for a model with no Messages API of its own by [@daavoo](https://github.com/daavoo) ([`dfe8949`](https://github.com/mozilla-ai/otari/commit/dfe8949d3f4b76934e4d45d26b4bd8f6b3137472))
- **providers:** Let an org provider key's default be removed in [#2401](https://github.com/mozilla-ai/otari/pull/2401) by [@hasangzl](https://github.com/hasangzl) ([`1dc0a19`](https://github.com/mozilla-ai/otari/commit/1dc0a191b6c017a84da54d37aae2eef1ca4bad35))
- **web:** Let organization admins set a member's ceiling on Members & roles in [#2402](https://github.com/mozilla-ai/otari/pull/2402) by [@hasangzl](https://github.com/hasangzl) ([`e55585e`](https://github.com/mozilla-ai/otari/commit/e55585e405a29fff1264a13f3453779e28b7a6e4))
- **web:** List the caller's models in the model access picker in [#2403](https://github.com/mozilla-ai/otari/pull/2403) by [@hasangzl](https://github.com/hasangzl) ([`425e3d3`](https://github.com/mozilla-ai/otari/commit/425e3d3f8971a994be24d539f32a72e9afbd6083))


### Features

- **usage:** Read request tags from an Otari-Tags header in [#2351](https://github.com/mozilla-ai/otari/pull/2351) by [@daavoo](https://github.com/daavoo) ([`5c17f63`](https://github.com/mozilla-ai/otari/commit/5c17f63f335d7a344c26cc5f9232935f1c3d558c))
- **BREAKING:** **providers:** Serve only declared providers, on the key their declaration names in [#2344](https://github.com/mozilla-ai/otari/pull/2344) by [@daavoo](https://github.com/daavoo) ([`a910770`](https://github.com/mozilla-ai/otari/commit/a910770a18da57c27bec10105500f17e15fef07f))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.27.0...v0.28.0
## [0.27.0](https://github.com/mozilla-ai/otari/releases/tag/v0.27.0) - 2026-10-16



### Bug Fixes

- **budgets:** Read the budget gate's timestamps back UTC-aware on SQLite in [#2349](https://github.com/mozilla-ai/otari/pull/2349) by [@daavoo](https://github.com/daavoo) ([`57b8e8c`](https://github.com/mozilla-ai/otari/commit/57b8e8c28a8ac6317b3b4947b95b01392afcb58f))
- **traces:** Keep every Sessions row on one line in [#2342](https://github.com/mozilla-ai/otari/pull/2342) by [@jigjigjig](https://github.com/jigjigjig) ([`28b580b`](https://github.com/mozilla-ai/otari/commit/28b580b4170b372b60a1b8fe341e7beed7590944))
- **inference:** Log port and reservation-move failures without their messages in [#2363](https://github.com/mozilla-ai/otari/pull/2363) by [@claude[bot]](https://github.com/claude[bot]) ([`199e9c9`](https://github.com/mozilla-ai/otari/commit/199e9c9a509797026f873b7009ba26d649b003bb))
- **ci:** Publish the smoke container on loopback, keep it for its log, and bound docker calls in [#2389](https://github.com/mozilla-ai/otari/pull/2389) by [@daavoo](https://github.com/daavoo) ([`7decee7`](https://github.com/mozilla-ai/otari/commit/7decee738f3b3ac0d9523d94d36d21505ddbe4e1))
- **dashboard:** Move Create organization into the switcher's organization section in [#2394](https://github.com/mozilla-ai/otari/pull/2394) by [@hasangzl](https://github.com/hasangzl) ([`a27d990`](https://github.com/mozilla-ai/otari/commit/a27d9903e446a5d807de7127b099a96a294f1eaa))


### Features

- **usage:** Tell an overlay about each usage row a request settles in [#2332](https://github.com/mozilla-ai/otari/pull/2332) by [@daavoo](https://github.com/daavoo) ([`c22d510`](https://github.com/mozilla-ai/otari/commit/c22d510beece49533e7a38dbb57a465c6ce8259d))
- **inference:** Send gemini the end-user identifier as a label by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`6482723`](https://github.com/mozilla-ai/otari/commit/6482723f7ac463948e0e0065b93125c42fb34fae))
- **inference:** Send meta the end-user identifier as safety_identifier in [#2339](https://github.com/mozilla-ai/otari/pull/2339) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`3d31f80`](https://github.com/mozilla-ai/otari/commit/3d31f80a9fb7d3fd6f250db9bd80baec1c410592))
- **usage:** Record on each usage row whether the deployment paid for it in [#2338](https://github.com/mozilla-ai/otari/pull/2338) by [@daavoo](https://github.com/daavoo) ([`e3d8de4`](https://github.com/mozilla-ai/otari/commit/e3d8de416ae3dc34ecc8ea91963dcfc744b672fc))
- **otlp:** Book Claude Platform spans once, at their cache convention in [#2340](https://github.com/mozilla-ai/otari/pull/2340) by [@daavoo](https://github.com/daavoo) ([`32b7da8`](https://github.com/mozilla-ai/otari/commit/32b7da88a1618e03db1dca31115136bbf3ac93f9))
- **routing:** Show the automatic fallbacks callers get in [#2343](https://github.com/mozilla-ai/otari/pull/2343) by [@hasangzl](https://github.com/hasangzl) ([`d18fd6e`](https://github.com/mozilla-ai/otari/commit/d18fd6eeb4a6f9b2ab61b9095afbc062197719b0))
- **keys:** Set a key's own budget from the keys page in [#2345](https://github.com/mozilla-ai/otari/pull/2345) by [@hasangzl](https://github.com/hasangzl) ([`739aa95`](https://github.com/mozilla-ai/otari/commit/739aa95ce80ca8e0b0f7c2b167cba94c4c8f2a2c))
- **mail:** Draw every account email in the dashboard's sign-in frame in [#2388](https://github.com/mozilla-ai/otari/pull/2388) by [@jigjigjig](https://github.com/jigjigjig) ([`6e28436`](https://github.com/mozilla-ai/otari/commit/6e284363cd24067164d124395abebece933fd1c5))
- **providers:** Hosted-provider tables, repositories and service in [#2010](https://github.com/mozilla-ai/otari/pull/2010) by [@tbille](https://github.com/tbille) ([`78158ac`](https://github.com/mozilla-ai/otari/commit/78158ac755bfadfe8b458869f816b5a12f7d139e))
- **providers:** Hosted-providers operator API and surface in [#2011](https://github.com/mozilla-ai/otari/pull/2011) by [@tbille](https://github.com/tbille) ([`a7a6bdb`](https://github.com/mozilla-ai/otari/commit/a7a6bdb0483770a097ed6860f7e0e2142402334d))
- **providers:** Serve hosted providers at dispatch in [#2013](https://github.com/mozilla-ai/otari/pull/2013) by [@tbille](https://github.com/tbille) ([`77823fb`](https://github.com/mozilla-ai/otari/commit/77823fb7882411941a00d64ab16002a81d79152b))
- **dashboard:** Hosted providers page on the deployment rail in [#2346](https://github.com/mozilla-ai/otari/pull/2346) by [@tbille](https://github.com/tbille) ([`359fa80`](https://github.com/mozilla-ai/otari/commit/359fa8029e3399f67b9439732e64386b933e300f))
- **catalog:** Hosted providers take part in discovery and health in [#2347](https://github.com/mozilla-ai/otari/pull/2347) by [@tbille](https://github.com/tbille) ([`81cdb13`](https://github.com/mozilla-ai/otari/commit/81cdb137036282db0acd00ad6d9c065c6b244c4f))
- **providers:** Hosted providers from config.yml and the environment in [#2348](https://github.com/mozilla-ai/otari/pull/2348) by [@tbille](https://github.com/tbille) ([`0817f88`](https://github.com/mozilla-ai/otari/commit/0817f88c140fefc66e52917d68a4abf5ec59f4db))
- **organizations:** Let owners and admins delete an organization with no usage in [#2395](https://github.com/mozilla-ai/otari/pull/2395) by [@hasangzl](https://github.com/hasangzl) ([`7e3c847`](https://github.com/mozilla-ai/otari/commit/7e3c84729697ae08b68793374c59d637be0eccc4))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.26.0...v0.27.0
## [0.26.0](https://github.com/mozilla-ai/otari/releases/tag/v0.26.0) - 2026-10-15



### Bug Fixes

- **catalog:** Fall back across a catalog ID spelled like a legacy provider/model selector in [#2311](https://github.com/mozilla-ai/otari/pull/2311) by [@hasangzl](https://github.com/hasangzl) ([`fe51209`](https://github.com/mozilla-ai/otari/commit/fe512090df240165a514102a7edc6ec0fd52b1a0))
- **tenancy:** Scope operator reads of budgets, usage, routing and traces to the active organization in [#2316](https://github.com/mozilla-ai/otari/pull/2316) by [@tbille](https://github.com/tbille) ([`4f78a9a`](https://github.com/mozilla-ai/otari/commit/4f78a9a728558fb175e4443cdf646e2d34fd6ece))
- **web:** Pin table body cells, not only their headers in [#2324](https://github.com/mozilla-ai/otari/pull/2324) by [@jigjigjig](https://github.com/jigjigjig) ([`c7c3d86`](https://github.com/mozilla-ai/otari/commit/c7c3d86b6676d58d442a12f99fc3d79dd10f2c23))
- **web:** Return to the linked page after Google or GitHub sign-in in [#2295](https://github.com/mozilla-ai/otari/pull/2295) by [@jigjigjig](https://github.com/jigjigjig) ([`b1db48c`](https://github.com/mozilla-ai/otari/commit/b1db48c1e6b1212d24afad5ea25036e1bd17705f))
- **dashboard:** Keep the parse failure as the cause of a non-JSON ApiError in [#2328](https://github.com/mozilla-ai/otari/pull/2328) by [@tbille](https://github.com/tbille) ([`3519633`](https://github.com/mozilla-ai/otari/commit/35196337894da697d7b6cad796752ff0029f63ee))
- **messages:** Name an upstream timeout in the mid-stream error event in [#2330](https://github.com/mozilla-ai/otari/pull/2330) by [@daavoo](https://github.com/daavoo) ([`402ad44`](https://github.com/mozilla-ai/otari/commit/402ad44b5f1ddad2b7c9d820fbb6dfe51b59c02a))
- **dashboard:** Hold the member rail until the organization context answers in [#2333](https://github.com/mozilla-ai/otari/pull/2333) by [@tbille](https://github.com/tbille) ([`b042f2a`](https://github.com/mozilla-ai/otari/commit/b042f2a94b1d379c6ee1d871e409dd73cc6ead58))
- **bedrock:** Wait 600s for a response instead of botocore's 60s in [#2331](https://github.com/mozilla-ai/otari/pull/2331) by [@daavoo](https://github.com/daavoo) ([`3ac2583`](https://github.com/mozilla-ai/otari/commit/3ac258324a4e294fc7108ef9179cad7b6f437ee6))
- **providers:** Share the caller's own session with the model-provider port in [#1410](https://github.com/mozilla-ai/otari/pull/1410) by [@AmirF194](https://github.com/AmirF194) ([`6b34b02`](https://github.com/mozilla-ai/otari/commit/6b34b02cc8240376ee838e30d562bfe9b86d03d7))


### Features

- **integrations:** Add pydantic-ai-otari and langchain-otari in [#2294](https://github.com/mozilla-ai/otari/pull/2294) by [@daavoo](https://github.com/daavoo) ([`4970f33`](https://github.com/mozilla-ai/otari/commit/4970f33591b5cd57c2ae9cc122fa32bae7c4f33d))
- **dashboard:** Simplify creating and reading routing policies in [#2312](https://github.com/mozilla-ai/otari/pull/2312) by [@hasangzl](https://github.com/hasangzl) ([`e8f045b`](https://github.com/mozilla-ai/otari/commit/e8f045b3720d3ed837d99522989d9f7e7f7e586d))
- **tools:** Report the gateway's web tool calls on Chat Completions in [#2313](https://github.com/mozilla-ai/otari/pull/2313) by [@aittalam](https://github.com/aittalam) ([`67c8a5f`](https://github.com/mozilla-ai/otari/commit/67c8a5f82d2e5b66e20235c042ed5c10bcee7a09))
- **web:** Show tool calls and allow several tools in playground chat in [#2314](https://github.com/mozilla-ai/otari/pull/2314) by [@hasangzl](https://github.com/hasangzl) ([`b0f250c`](https://github.com/mozilla-ai/otari/commit/b0f250c81e81dfbd23e60ddad6884043e3be34b0))
- **any-search:** Add the Mojeek adapter in [#2315](https://github.com/mozilla-ai/otari/pull/2315) by [@aittalam](https://github.com/aittalam) ([`a947b88`](https://github.com/mozilla-ai/otari/commit/a947b886c7293b37589044336490f5b9a6cd2bff))
- **any-fetch:** Add the Tabstack extract adapter in [#2317](https://github.com/mozilla-ai/otari/pull/2317) by [@aittalam](https://github.com/aittalam) ([`ed4e8c8`](https://github.com/mozilla-ai/otari/commit/ed4e8c863f70fe504573c3077b2640d9324df37d))
- **web:** A Sessions page under Observe for agent traces in [#2219](https://github.com/mozilla-ai/otari/pull/2219) by [@jigjigjig](https://github.com/jigjigjig) ([`c8077a8`](https://github.com/mozilla-ai/otari/commit/c8077a80aff9cff0f1fd5585d74e750ee28eefad))
- **admin:** Paginate the deployment Accounts page and search it by name or email in [#2323](https://github.com/mozilla-ai/otari/pull/2323) by [@tbille](https://github.com/tbille) ([`e5f4f62`](https://github.com/mozilla-ai/otari/commit/e5f4f6233502372d42e495c9f458a4e82eedc606))
- **web:** Show model capabilities as a labeled row with explanations in [#2325](https://github.com/mozilla-ai/otari/pull/2325) by [@tbille](https://github.com/tbille) ([`648670c`](https://github.com/mozilla-ai/otari/commit/648670c216979779c15d72bf15cb6f26f46a7722))
- **pricing:** Add a models.dev price index in [#2131](https://github.com/mozilla-ai/otari/pull/2131) by [@tbille](https://github.com/tbille) ([`6b21602`](https://github.com/mozilla-ai/otari/commit/6b21602044e9ba5a8c712e79e3964b740dec1f36))
- **pricing:** Run the pricing snapshot lifecycle on models.dev in [#2132](https://github.com/mozilla-ai/otari/pull/2132) by [@tbille](https://github.com/tbille) ([`a60fd01`](https://github.com/mozilla-ai/otari/commit/a60fd0171221693328c8bbecdbe7f01610a1a2d0))
- **BREAKING:** **pricing:** Price from models.dev instead of genai-prices in [#2133](https://github.com/mozilla-ai/otari/pull/2133) by [@tbille](https://github.com/tbille) ([`82a4289`](https://github.com/mozilla-ai/otari/commit/82a4289874922b5c8cc480b097e6d676905dcda0))
- **billing:** Charge deployment-paid inference to the organization's funds in [#2305](https://github.com/mozilla-ai/otari/pull/2305) by [@daavoo](https://github.com/daavoo) ([`90b3754`](https://github.com/mozilla-ai/otari/commit/90b3754c394c103ea322a7e1d886df340850ab20))
- **traces:** Open an Activity request's LLM call in its session in [#2335](https://github.com/mozilla-ai/otari/pull/2335) by [@jigjigjig](https://github.com/jigjigjig) ([`a39bd46`](https://github.com/mozilla-ai/otari/commit/a39bd46fecc90cb129dcffa9c052958f7d25e4ef))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.25.0...v0.26.0
## [0.25.0](https://github.com/mozilla-ai/otari/releases/tag/v0.25.0) - 2026-10-14



### Bug Fixes

- Log database errors by SQLSTATE, never by their values in [#2254](https://github.com/mozilla-ai/otari/pull/2254) by [@daavoo](https://github.com/daavoo) ([`992df95`](https://github.com/mozilla-ai/otari/commit/992df95505870edeb2447e4c9eada9a102cac271))
- **pricing:** Answer invalid_model for an unknown model before the pricing gate in [#2266](https://github.com/mozilla-ai/otari/pull/2266) by [@daavoo](https://github.com/daavoo) ([`e5be6da`](https://github.com/mozilla-ai/otari/commit/e5be6da167e7025ade7e0f8c9fd31bebadc4f6f1))
- **web:** Show "Can't reach the gateway" only when it stays unreachable in [#2268](https://github.com/mozilla-ai/otari/pull/2268) by [@daavoo](https://github.com/daavoo) ([`3fb4474`](https://github.com/mozilla-ai/otari/commit/3fb44742b4110401169924f51b3bfb2497749d10))
- **chat:** Treat a completion with no choices as a provider error in [#2269](https://github.com/mozilla-ai/otari/pull/2269) by [@daavoo](https://github.com/daavoo) ([`dd553cc`](https://github.com/mozilla-ai/otari/commit/dd553cc309a3af4fc779d003f3b7d990b893ccf8))
- **tools:** Use the provider's own tools unless a fallback needs Otari's in [#2263](https://github.com/mozilla-ai/otari/pull/2263) by [@hasangzl](https://github.com/hasangzl) ([`c7acd73`](https://github.com/mozilla-ai/otari/commit/c7acd733180285d77dff2a9e038fab5ddc6a33c0))
- **web:** Offer to price a model only on a request it served in [#2271](https://github.com/mozilla-ai/otari/pull/2271) by [@daavoo](https://github.com/daavoo) ([`d307183`](https://github.com/mozilla-ai/otari/commit/d307183129fc1342ec6c89ced7f9229f734343b1))
- **auth:** Refuse closed signup for an identity the roster no longer holds in [#2276](https://github.com/mozilla-ai/otari/pull/2276) by [@tbille](https://github.com/tbille) ([`09ea4d0`](https://github.com/mozilla-ai/otari/commit/09ea4d0dd98463cb93846e3cd9e80efe689d4ae4))
- **organizations:** Require a membership to create one where signup is closed in [#2277](https://github.com/mozilla-ai/otari/pull/2277) by [@tbille](https://github.com/tbille) ([`66d2bef`](https://github.com/mozilla-ai/otari/commit/66d2befb598e9c2430be7749721ddaab81c968be))
- **auth:** Hold a provider sign-in to closed signup's live-membership rule in [#2280](https://github.com/mozilla-ai/otari/pull/2280) by [@tbille](https://github.com/tbille) ([`eae6dd7`](https://github.com/mozilla-ai/otari/commit/eae6dd7dbca931a9a3fea5b4cd3e04115f9325fa))
- **auth:** Let a password reset claim an account nobody has signed in to in [#2281](https://github.com/mozilla-ai/otari/pull/2281) by [@tbille](https://github.com/tbille) ([`baf148e`](https://github.com/mozilla-ai/otari/commit/baf148e22b9190ad07b24b6c6d6769adf384633c))
- **BREAKING:** **auth:** Verify a signup only with its own password, and hold every claim to one rule in [#2288](https://github.com/mozilla-ai/otari/pull/2288) by [@tbille](https://github.com/tbille) ([`f86f280`](https://github.com/mozilla-ai/otari/commit/f86f280eaaa8d911647f2b522cca126c3c974693))
- **organizations:** Close stale invitation links and give a claimed identity a home in [#2289](https://github.com/mozilla-ai/otari/pull/2289) by [@tbille](https://github.com/tbille) ([`44f4645`](https://github.com/mozilla-ai/otari/commit/44f4645f3d786c4ffd5b1a03bf290681b02f610c))
- **web:** Send an invitee with no organization to their invitations in [#2279](https://github.com/mozilla-ai/otari/pull/2279) by [@tbille](https://github.com/tbille) ([`b5b38f6`](https://github.com/mozilla-ai/otari/commit/b5b38f64dcb572ef28db6274ddb2d67704a8e896))
- **web:** Give a signed-in person with no organization a working dashboard in [#2290](https://github.com/mozilla-ai/otari/pull/2290) by [@tbille](https://github.com/tbille) ([`b0a5fc8`](https://github.com/mozilla-ai/otari/commit/b0a5fc803877fd3e76a45594e0cbca95e5133b9b))
- **budgets:** Refuse a blocked owner's service key on the end-user routes in [#2287](https://github.com/mozilla-ai/otari/pull/2287) by [@claude[bot]](https://github.com/claude[bot]) ([`a592188`](https://github.com/mozilla-ai/otari/commit/a59218870ba7c5bdfb8ca64742b9115f8b03f5c8))
- **BREAKING:** **identity:** Key OAuth sign-in on the provider subject in [#2236](https://github.com/mozilla-ai/otari/pull/2236) by [@peteski22](https://github.com/peteski22) ([`ad2b5e5`](https://github.com/mozilla-ai/otari/commit/ad2b5e54bbd25c9959b5abfa403387cd1ce7924c))
- **identity:** Require the published terms when a provider sign-in creates an account in [#2297](https://github.com/mozilla-ai/otari/pull/2297) by [@tbille](https://github.com/tbille) ([`195ef37`](https://github.com/mozilla-ai/otari/commit/195ef3772b0d3bb2a1547d1c806ed18d7517a79f))
- **identity:** Give locked-out members a way back and say why auth refuses in [#2298](https://github.com/mozilla-ai/otari/pull/2298) by [@tbille](https://github.com/tbille) ([`ef9a86a`](https://github.com/mozilla-ai/otari/commit/ef9a86ab699ef59ab0c8af0807b884da82fb78eb))
- **invitations:** Bound invitation mail, reissue lost links, and say how an invitee gets in in [#2299](https://github.com/mozilla-ai/otari/pull/2299) by [@tbille](https://github.com/tbille) ([`812ed9a`](https://github.com/mozilla-ai/otari/commit/812ed9a78fdfdc633941ea698c61c043eb388599))
- **organizations:** Give an unwanted address its organization when it is claimed in [#2300](https://github.com/mozilla-ai/otari/pull/2300) by [@tbille](https://github.com/tbille) ([`425e674`](https://github.com/mozilla-ai/otari/commit/425e674caaca8e43424553e5723d0fe80bb0102c))
- **dashboard:** Smooth the sign-in pages found rough in the auth QA pass in [#2301](https://github.com/mozilla-ai/otari/pull/2301) by [@tbille](https://github.com/tbille) ([`11a2a4f`](https://github.com/mozilla-ai/otari/commit/11a2a4f6cf61068bfef360f80ccf22034b7295ab))


### Features

- **routing:** Name the serving model in an Otari-Model header in [#2262](https://github.com/mozilla-ai/otari/pull/2262) by [@hasangzl](https://github.com/hasangzl) ([`c1227f3`](https://github.com/mozilla-ai/otari/commit/c1227f35f735ff51e1617d9a23f74ba69ffd39ce))
- **budgets:** Send Retry-After when a budget refuses a request in [#2265](https://github.com/mozilla-ai/otari/pull/2265) by [@daavoo](https://github.com/daavoo) ([`6e187a9`](https://github.com/mozilla-ai/otari/commit/6e187a9a3d8b1840d0a91296dd75a1625b96ca13))
- **budgets:** Let a service key manage its own end users in [#2267](https://github.com/mozilla-ai/otari/pull/2267) by [@daavoo](https://github.com/daavoo) ([`d149ef7`](https://github.com/mozilla-ai/otari/commit/d149ef777ed4c280e7d52f8da475b91da09f0392))
- **tools:** Take over Anthropic's web fetch with an Otari-Web-Fetch header in [#2264](https://github.com/mozilla-ai/otari/pull/2264) by [@hasangzl](https://github.com/hasangzl) ([`a745195`](https://github.com/mozilla-ai/otari/commit/a74519514e2be8b46f655ce5f92521cc43aab1d6))
- **any-search:** Check Exa's answer fields and run live tests in CI in [#2272](https://github.com/mozilla-ai/otari/pull/2272) by [@aittalam](https://github.com/aittalam) ([`f5ff91a`](https://github.com/mozilla-ai/otari/commit/f5ff91a62fb7b260c7bf0146ff2d20ea5cf5ef1b))
- **search:** Run the direct endpoint on any-search in [#2273](https://github.com/mozilla-ai/otari/pull/2273) by [@aittalam](https://github.com/aittalam) ([`0ce9057`](https://github.com/mozilla-ai/otari/commit/0ce90577fce23470e7d159f4b2925f9490358f57))
- **budgets:** Accept end-user ids that contain '/' in [#2292](https://github.com/mozilla-ai/otari/pull/2292) by [@daavoo](https://github.com/daavoo) ([`bb59024`](https://github.com/mozilla-ai/otari/commit/bb59024e704bd5b0a44981510b791cb130cc6e66))
- **tools:** Let one request combine web tools, code execution and MCP in [#2274](https://github.com/mozilla-ai/otari/pull/2274) by [@hasangzl](https://github.com/hasangzl) ([`af3fd2a`](https://github.com/mozilla-ai/otari/commit/af3fd2aea796ce312a1344114a4f4b19298eede8))
- **tools:** Choose what a workspace with no tool policy gets in [#2296](https://github.com/mozilla-ai/otari/pull/2296) by [@daavoo](https://github.com/daavoo) ([`4101863`](https://github.com/mozilla-ai/otari/commit/41018632d00876193cf5274731d238fe9b8d8f4e))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.24.0...v0.25.0
## [0.24.0](https://github.com/mozilla-ai/otari/releases/tag/v0.24.0) - 2026-10-13



### Features

- **any-search:** Add --describe to the any-search and any-fetch CLIs in [#2248](https://github.com/mozilla-ai/otari/pull/2248) by [@aittalam](https://github.com/aittalam) ([`4da4c60`](https://github.com/mozilla-ai/otari/commit/4da4c60421f1be183a59d39bfb51ff947ac421d5))
- **traces:** Record a trace for every completion served in [#2087](https://github.com/mozilla-ai/otari/pull/2087) by [@agpituk](https://github.com/agpituk) ([`086274e`](https://github.com/mozilla-ai/otari/commit/086274e47fb4a55bd81b9ff4048ff3e3134ed119))
- **traces:** Group a session's requests into one trace in [#2088](https://github.com/mozilla-ai/otari/pull/2088) by [@agpituk](https://github.com/agpituk) ([`7cd0658`](https://github.com/mozilla-ai/otari/commit/7cd06584e93da17ffc39427ca064fe7140dee078))
- **traces:** Keep the spans instrumented agents export over OTLP in [#2089](https://github.com/mozilla-ai/otari/pull/2089) by [@agpituk](https://github.com/agpituk) ([`bd875c2`](https://github.com/mozilla-ai/otari/commit/bd875c2c21ecc8b46d13a8b42e740c926418dd58))
- **traces:** Read agent sessions back through a trace API in [#2090](https://github.com/mozilla-ai/otari/pull/2090) by [@agpituk](https://github.com/agpituk) ([`a57d065`](https://github.com/mozilla-ai/otari/commit/a57d0650c5247ba39ad67537a2f529605bd687e5))
- **web:** Explore agent sessions on the Activity page in [#2091](https://github.com/mozilla-ai/otari/pull/2091) by [@agpituk](https://github.com/agpituk) ([`0f43561`](https://github.com/mozilla-ai/otari/commit/0f43561556091c0c3a5b0fcd96308474bcaa3623))
- **web:** Open a session in a side panel, sessions and requests in one list in [#2094](https://github.com/mozilla-ai/otari/pull/2094) by [@agpituk](https://github.com/agpituk) ([`6906ae6`](https://github.com/mozilla-ai/otari/commit/6906ae635324964b73a35c34a4222681cbc3ea68))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.23.0...v0.24.0
## [0.23.0](https://github.com/mozilla-ai/otari/releases/tag/v0.23.0) - 2026-10-13



### Features

- **config:** Declare budgets and API keys in config.yml in [#2186](https://github.com/mozilla-ai/otari/pull/2186) by [@daavoo](https://github.com/daavoo) ([`25de977`](https://github.com/mozilla-ai/otari/commit/25de977174aa0272d647be164240f401b83803c5))
- **traces:** Store agent traces in a traces domain in [#2086](https://github.com/mozilla-ai/otari/pull/2086) by [@agpituk](https://github.com/agpituk) ([`9353d75`](https://github.com/mozilla-ai/otari/commit/9353d751f8ce4198c27800fe2f07447849c175b6))


### Performance

- **usage:** Keep telemetry ingest from starving the request pool in [#2251](https://github.com/mozilla-ai/otari/pull/2251) by [@daavoo](https://github.com/daavoo) ([`144c2a3`](https://github.com/mozilla-ai/otari/commit/144c2a3edd7d79c4ced023ae3f22baf1a653ec0c))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.22.0...v0.23.0
## [0.22.0](https://github.com/mozilla-ai/otari/releases/tag/v0.22.0) - 2026-10-13



### Bug Fixes

- **models:** Report models' ctx window and output limit in the model list in [#2214](https://github.com/mozilla-ai/otari/pull/2214) by [@aittalam](https://github.com/aittalam) ([`3f8f9e6`](https://github.com/mozilla-ai/otari/commit/3f8f9e6d94580d55b732063a9efa0aa3fd224a48))
- **playground:** Ignore the body user when deriving the end-user identifier by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`bb6a141`](https://github.com/mozilla-ai/otari/commit/bb6a14143312d0a4ddc4ad89435b19ca90a3f89f))
- **playground:** Stop forwarding the body user to the data plane in [#2247](https://github.com/mozilla-ai/otari/pull/2247) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`87361da`](https://github.com/mozilla-ai/otari/commit/87361da6f1319197d6ceef6d29615cbbdc40ec5e))
- **web:** Lay data tables out as cards on a phone and wrap their empty messages in [#2227](https://github.com/mozilla-ai/otari/pull/2227) by [@jigjigjig](https://github.com/jigjigjig) ([`d1cf05e`](https://github.com/mozilla-ai/otari/commit/d1cf05ec79b16fcbb03acaf7800c69bafc61b331))
- **pricing:** Price pass-through usage by the rate's unit in [#2241](https://github.com/mozilla-ai/otari/pull/2241) by [@tbille](https://github.com/tbille) ([`ab5d3f1`](https://github.com/mozilla-ai/otari/commit/ab5d3f115a5b43b78f31b5436a432d771ff5a314))
- **hybrid:** Serve embeddings, rerank, images, audio and moderations on the data plane in [#2240](https://github.com/mozilla-ai/otari/pull/2240) by [@tbille](https://github.com/tbille) ([`9f341a8`](https://github.com/mozilla-ai/otari/commit/9f341a8735e3f5af1cf624b811dae3508dce0d0b))
- **dashboard:** Lay the budgets table out in one line per row in [#2249](https://github.com/mozilla-ai/otari/pull/2249) by [@jigjigjig](https://github.com/jigjigjig) ([`61b22c3`](https://github.com/mozilla-ai/otari/commit/61b22c3862336ab2c0b1b466631ecc909322e85c))


### Features

- **config:** Add the provider user identifier settings by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`1d183d3`](https://github.com/mozilla-ai/otari/commit/1d183d3b6abd148374a1dd9d09fa01348f25bb01))
- **chat:** Send providers a per-end-user identifier by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2b17470`](https://github.com/mozilla-ai/otari/commit/2b174706b437b15a5490bbdc57ca2c4b72ffd57b))
- **responses:** Send a safety identifier to providers by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`e5c8949`](https://github.com/mozilla-ai/otari/commit/e5c894925b7920bd094628e3023011d4783043c5))
- **messages:** Replace the caller's metadata.user_id with the identifier by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`298dbd8`](https://github.com/mozilla-ai/otari/commit/298dbd8c6e3a4e420f7b7e8ea8221dd9dcb6180b))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.21.0...v0.22.0
## [0.21.0](https://github.com/mozilla-ai/otari/releases/tag/v0.21.0) - 2026-10-12



### Bug Fixes

- **streaming:** Carry cost on a finish chunk that reports usage in [#2205](https://github.com/mozilla-ai/otari/pull/2205) by [@tbille](https://github.com/tbille) ([`de99264`](https://github.com/mozilla-ai/otari/commit/de9926495e88a60fa37244e45e0a8cc2bc7b4a66))
- **providers:** Tell OpenAI and Anthropic SDK clients not to retry a provider failure resending cannot fix in [#2207](https://github.com/mozilla-ai/otari/pull/2207) by [@tbille](https://github.com/tbille) ([`54c1dfb`](https://github.com/mozilla-ai/otari/commit/54c1dfb7f891eb169d25c797f2ae92129de8f619))
- **errors:** Answer a provider rejection with the provider's own sentence in [#2206](https://github.com/mozilla-ai/otari/pull/2206) by [@tbille](https://github.com/tbille) ([`8f8180d`](https://github.com/mozilla-ai/otari/commit/8f8180dbd922d66e7735e389e229f38746d540fa))
- **budgets:** Say when a request's estimate does not fit the remaining budget in [#2215](https://github.com/mozilla-ai/otari/pull/2215) by [@tbille](https://github.com/tbille) ([`d19cd1b`](https://github.com/mozilla-ai/otari/commit/d19cd1bbbab833445890bcc980a7ba41203b3ec4))
- **catalog:** List models at the rate they bill and keep alias and selector errors accurate in [#2217](https://github.com/mozilla-ai/otari/pull/2217) by [@tbille](https://github.com/tbille) ([`78ac731`](https://github.com/mozilla-ai/otari/commit/78ac7312e2370816e22a56a07547ab2b49d752f1))
- **inference:** Classify provider errors and interrupted streams in [#2218](https://github.com/mozilla-ai/otari/pull/2218) by [@tbille](https://github.com/tbille) ([`a1abf47`](https://github.com/mozilla-ai/otari/commit/a1abf47cb4c25d5a0bb6ed5a9a1db26808cd8ab7))
- **inference:** Name every spelling an unresolvable model can be sent as in [#2222](https://github.com/mozilla-ai/otari/pull/2222) by [@tbille](https://github.com/tbille) ([`199fd54`](https://github.com/mozilla-ai/otari/commit/199fd542d2d20fb50f79713921f0480683144c3e))
- **inference:** Name the pass-through pricing refusal and document sub-micro-dollar costs in [#2231](https://github.com/mozilla-ai/otari/pull/2231) by [@tbille](https://github.com/tbille) ([`3686dba`](https://github.com/mozilla-ai/otari/commit/3686dbad0d2a72859dd030b01b1b2f8d35ac5157))
- **inference:** Answer an image sent to a text-only model with one 400 and code in [#2232](https://github.com/mozilla-ai/otari/pull/2232) by [@tbille](https://github.com/tbille) ([`9272faa`](https://github.com/mozilla-ai/otari/commit/9272faa24179d28799617739da12c9419fbd3450))
- **web:** Point a new organization with no provider at its first step in [#2223](https://github.com/mozilla-ai/otari/pull/2223) by [@jigjigjig](https://github.com/jigjigjig) ([`b115ae8`](https://github.com/mozilla-ai/otari/commit/b115ae855dfa4ebc77c642e2edb62fb60bc81f1f))
- **web:** Make the New key dialog say what it needs in [#2224](https://github.com/mozilla-ai/otari/pull/2224) by [@jigjigjig](https://github.com/jigjigjig) ([`fcff74b`](https://github.com/mozilla-ai/otari/commit/fcff74b63482980a6acac8d9d6d0dacdfc04ff7c))
- **web:** Plain-language copy and clearer toggle, menu and dead-end states in [#2225](https://github.com/mozilla-ai/otari/pull/2225) by [@jigjigjig](https://github.com/jigjigjig) ([`267b4d5`](https://github.com/mozilla-ai/otari/commit/267b4d5ff2ea80dcc33e59373fd204edae639944))
- **pricing:** Name the real cause when an unpriced model is refused in [#2233](https://github.com/mozilla-ai/otari/pull/2233) by [@tbille](https://github.com/tbille) ([`7a35d75`](https://github.com/mozilla-ai/otari/commit/7a35d75f182159eb96eb3c9e396b5344653bf0c1))
- **routing:** Hold a fallback on its own provider's budgets in [#2138](https://github.com/mozilla-ai/otari/pull/2138) by [@peteski22](https://github.com/peteski22) ([`0491f82`](https://github.com/mozilla-ai/otari/commit/0491f826bc6333b472f763d4f4c0a4f28d5e9e1a))
- **catalog:** Serve a provider's undated model name from an organization key's dated build in [#2230](https://github.com/mozilla-ai/otari/pull/2230) by [@tbille](https://github.com/tbille) ([`6c93258`](https://github.com/mozilla-ai/otari/commit/6c93258330302502f0d20c40838b3f3dd46292b3))


### Features

- **routing:** Choose subagent candidates by harness by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`9e844be`](https://github.com/mozilla-ai/otari/commit/9e844beff432f33f55c3fa720a8dfcca898e0382))
- **tools:** Add the web search resolver and move the web tool names in [#2216](https://github.com/mozilla-ai/otari/pull/2216) by [@aittalam](https://github.com/aittalam) ([`7cd1b2e`](https://github.com/mozilla-ai/otari/commit/7cd1b2e1aef44cc4579e84609befa7b7f02b9634))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.20.0...v0.21.0
## [0.20.0](https://github.com/mozilla-ai/otari/releases/tag/v0.20.0) - 2026-10-12



### Bug Fixes

- **providers:** Ignore a config provider entry that declares no credential in [#2167](https://github.com/mozilla-ai/otari/pull/2167) by [@tbille](https://github.com/tbille) ([`70fd541`](https://github.com/mozilla-ai/otari/commit/70fd5410283af4a3cb95c2a92e992bb1bc112cc6))
- **providers:** Refuse a request for an unconfigured provider with a 424 in [#2168](https://github.com/mozilla-ai/otari/pull/2168) by [@tbille](https://github.com/tbille) ([`fe9d45e`](https://github.com/mozilla-ai/otari/commit/fe9d45e5986def1866903027c42aede0be8145f0))
- **providers:** Explain why an organization provider key refuses a model in [#2169](https://github.com/mozilla-ai/otari/pull/2169) by [@tbille](https://github.com/tbille) ([`3158e38`](https://github.com/mozilla-ai/otari/commit/3158e38fd6460ce48e0276e4309d2401b1e0d2f6))
- **providers:** Let require_pricing: false serve unpriced organization-key models in [#2170](https://github.com/mozilla-ai/otari/pull/2170) by [@tbille](https://github.com/tbille) ([`9bf6544`](https://github.com/mozilla-ai/otari/commit/9bf6544c270305157bc4041876d7bfbef8553224))
- **discovery:** Ask Cohere for its largest model page in [#2171](https://github.com/mozilla-ai/otari/pull/2171) by [@tbille](https://github.com/tbille) ([`5dc5c17`](https://github.com/mozilla-ai/otari/commit/5dc5c17b89d726c420ae6b4f4ed2364f249c9bf8))
- **rerank:** Bill rerank per search unit on a per-request price in [#2172](https://github.com/mozilla-ai/otari/pull/2172) by [@tbille](https://github.com/tbille) ([`d0898e4`](https://github.com/mozilla-ai/otari/commit/d0898e472ea827228e62b25caf1b75802662ea3b))
- **catalog:** Keep an aliased model in the grouped catalog in [#2173](https://github.com/mozilla-ai/otari/pull/2173) by [@tbille](https://github.com/tbille) ([`501ea1a`](https://github.com/mozilla-ai/otari/commit/501ea1a2cc579b35d16afd240f7605f5eef90ffa))
- **dashboard:** Open a provider key's models below the key table in [#2174](https://github.com/mozilla-ai/otari/pull/2174) by [@tbille](https://github.com/tbille) ([`68633df`](https://github.com/mozilla-ai/otari/commit/68633df9ca6883deebff26e54c50e2966f37fad4))
- **overview:** Judge budgets enforced through scoped budgets in [#2175](https://github.com/mozilla-ai/otari/pull/2175) by [@tbille](https://github.com/tbille) ([`279f788`](https://github.com/mozilla-ai/otari/commit/279f788aecab57d8aa9300acf54cb066ed32f1d1))
- **dashboard:** Let the price forms set a per-request or per-image rate in [#2176](https://github.com/mozilla-ai/otari/pull/2176) by [@tbille](https://github.com/tbille) ([`76c8589`](https://github.com/mozilla-ai/otari/commit/76c858944f536812e64a156af3e7070c9e3552ff))
- **pricing:** Keep config rates for search tools in [#2162](https://github.com/mozilla-ai/otari/pull/2162) by [@daavoo](https://github.com/daavoo) ([`c5a05e5`](https://github.com/mozilla-ai/otari/commit/c5a05e53e9121f3693f18630474ea487d47e5d23))
- **metrics:** Label requests by full route template on FastAPI 0.137+ in [#2183](https://github.com/mozilla-ai/otari/pull/2183) by [@daavoo](https://github.com/daavoo) ([`21e7716`](https://github.com/mozilla-ai/otari/commit/21e7716073de1fc3854e7d7b646cac4b3536427e))
- **streaming:** Code the error event when the provider fails a stream in [#2165](https://github.com/mozilla-ai/otari/pull/2165) by [@daavoo](https://github.com/daavoo) ([`444dc0a`](https://github.com/mozilla-ai/otari/commit/444dc0a7a0f90d00628eed7eae5b5a4e593b92a7))
- **dashboard:** Stop promising the accept link after the invite email goes out in [#2182](https://github.com/mozilla-ai/otari/pull/2182) by [@daavoo](https://github.com/daavoo) ([`6dd10f2`](https://github.com/mozilla-ai/otari/commit/6dd10f2716dfea673401117a097376d94431df25))
- **discovery:** Ask Cohere for its largest model page for stored provider keys in [#2187](https://github.com/mozilla-ai/otari/pull/2187) by [@tbille](https://github.com/tbille) ([`dd5828d`](https://github.com/mozilla-ai/otari/commit/dd5828d4b1279138c0f98e381702361f5ce42a49))
- **providers:** Refuse a request with a 424 when the provider rejects the gateway's credential in [#2193](https://github.com/mozilla-ai/otari/pull/2193) by [@tbille](https://github.com/tbille) ([`64e3743`](https://github.com/mozilla-ai/otari/commit/64e3743d6010133e50c551400f0e1b08a0d10826))
- **passthrough:** Answer a provider's client error with a 4xx instead of a 502 in [#2191](https://github.com/mozilla-ai/otari/pull/2191) by [@tbille](https://github.com/tbille) ([`079f82a`](https://github.com/mozilla-ai/otari/commit/079f82a07d1840c244b546f451257d51830c2059))
- **streaming:** Answer a stream that fails before its first chunk with the error's own status in [#2192](https://github.com/mozilla-ai/otari/pull/2192) by [@tbille](https://github.com/tbille) ([`b27a81e`](https://github.com/mozilla-ai/otari/commit/b27a81ee9ff01df8ac7c8ac669d0366d8f86a84f))


### Features

- **BREAKING:** **gateway:** Turn in-product feedback back on by default in [#2178](https://github.com/mozilla-ai/otari/pull/2178) by [@jigjigjig](https://github.com/jigjigjig) ([`b804b06`](https://github.com/mozilla-ai/otari/commit/b804b0687344bf13e2ddd0ec863e6c5766af1876))
- **routing:** Name the serving provider and fallback in response headers in [#2163](https://github.com/mozilla-ai/otari/pull/2163) by [@daavoo](https://github.com/daavoo) ([`7bfefd8`](https://github.com/mozilla-ai/otari/commit/7bfefd8539bfca56ba277e136fc7511c18251d3b))
- **errors:** Give request validation failures the invalid_request code in [#2164](https://github.com/mozilla-ai/otari/pull/2164) by [@daavoo](https://github.com/daavoo) ([`9f8a087`](https://github.com/mozilla-ai/otari/commit/9f8a087f116d66f6849d3af8701ae952dd0b6324))
- **tools:** Serve the provider catalogs from any-search and any-fetch in [#2181](https://github.com/mozilla-ai/otari/pull/2181) by [@aittalam](https://github.com/aittalam) ([`50a9a3c`](https://github.com/mozilla-ai/otari/commit/50a9a3cc8d69f9a3e4fc5fc3805851f245a83fbb))
- **providers:** Configure provider SDK retries, and skip them before a failover in [#2166](https://github.com/mozilla-ai/otari/pull/2166) by [@daavoo](https://github.com/daavoo) ([`4abc2e0`](https://github.com/mozilla-ai/otari/commit/4abc2e01bc70d79d61a2afc837852ea8632180f7))
- **tools:** Add fetch instances and connection tests to search-tools in [#2180](https://github.com/mozilla-ai/otari/pull/2180) by [@aittalam](https://github.com/aittalam) ([`24514e2`](https://github.com/mozilla-ai/otari/commit/24514e222f19325d66d876dd75b46c596014c8c7))
- **embeddings:** Report the cost and pricing source in the embeddings usage in [#2188](https://github.com/mozilla-ai/otari/pull/2188) by [@tbille](https://github.com/tbille) ([`e45a04c`](https://github.com/mozilla-ai/otari/commit/e45a04ca0707b07f656d0e6f079143e9ad8fb7a8))
- **embeddings:** Forward input_type to providers that take it in [#2190](https://github.com/mozilla-ai/otari/pull/2190) by [@tbille](https://github.com/tbille) ([`ac133c8`](https://github.com/mozilla-ai/otari/commit/ac133c8e1c3d5bf1db07656b862553a9d5267dc7))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.19.0...v0.20.0
## [0.19.0](https://github.com/mozilla-ai/otari/releases/tag/v0.19.0) - 2026-10-09



### Bug Fixes

- **responses:** Drop echoed bridge reasoning ids and fall back to chat when /responses is missing in [#2129](https://github.com/mozilla-ai/otari/pull/2129) by [@tbille](https://github.com/tbille) ([`d4d60fa`](https://github.com/mozilla-ai/otari/commit/d4d60fa29e38623dd0daa6947907409edd613f1a))
- Address review findings on the hot-path PR by [@daavoo](https://github.com/daavoo) ([`95e8002`](https://github.com/mozilla-ai/otari/commit/95e8002e5039f5bdd688a1d5f20d356217d7b85d))
- **budgets:** Give back the ceilings' holds when a failed commit did not land in [#2016](https://github.com/mozilla-ai/otari/pull/2016) by [@daavoo](https://github.com/daavoo) ([`a931afe`](https://github.com/mozilla-ai/otari/commit/a931afe07bb483ec29f14cad0f0090420be8559d))
- **responses:** Resolve item_reference when serving Responses through chat completions in [#2142](https://github.com/mozilla-ai/otari/pull/2142) by [@tbille](https://github.com/tbille) ([`6cc40bb`](https://github.com/mozilla-ai/otari/commit/6cc40bba74449c4a32ab8e900c041b35c81f19d9))
- **pricing:** Settle per-request charge lines at the rounded cost and fix CI in [#2141](https://github.com/mozilla-ai/otari/pull/2141) by [@daavoo](https://github.com/daavoo) ([`5b3e67c`](https://github.com/mozilla-ai/otari/commit/5b3e67c6ae4085ea97ba46a24509fb98a80cd0cf))
- **mail:** Check an address's shape in linear time in [#2159](https://github.com/mozilla-ai/otari/pull/2159) by [@daavoo](https://github.com/daavoo) ([`734263f`](https://github.com/mozilla-ai/otari/commit/734263f5cff19a9122c3e7687707399068d2a10d))
- **messages:** Fail a stream that ends without message_stop in [#2147](https://github.com/mozilla-ai/otari/pull/2147) by [@daavoo](https://github.com/daavoo) ([`16f7214`](https://github.com/mozilla-ai/otari/commit/16f7214d0988e23d7cc7e72952190add5d7664cb))


### Features

- **any-search:** Add the Exa search and contents adapters in [#2126](https://github.com/mozilla-ai/otari/pull/2126) by [@aittalam](https://github.com/aittalam) ([`0b3a968`](https://github.com/mozilla-ai/otari/commit/0b3a968d0ec1aa00a07dd31d8857fee777cb113d))
- **tools:** Add search and fetch instances to the web tool settings in [#2128](https://github.com/mozilla-ai/otari/pull/2128) by [@aittalam](https://github.com/aittalam) ([`118c3a7`](https://github.com/mozilla-ai/otari/commit/118c3a71d423ff78399b23ceaff825e40109e723))
- **pricing:** Charge completion models priced per request a flat amount per call by [@daavoo](https://github.com/daavoo) ([`7327642`](https://github.com/mozilla-ai/otari/commit/73276420c117b84e838d07e98377ed8ee0cbfd9b))


### Other

- Potential fix for code scanning alert no. 1: Untrusted Checkout TOCTOU in [#2122](https://github.com/mozilla-ai/otari/pull/2122) by [@peteski22](https://github.com/peteski22) ([`4796ee1`](https://github.com/mozilla-ai/otari/commit/4796ee167bef5d43b8caa409228d3c1bbf538734))


### Performance

- **docker:** Compile bytecode when the image is built in [#2121](https://github.com/mozilla-ai/otari/pull/2121) by [@daavoo](https://github.com/daavoo) ([`af9414b`](https://github.com/mozilla-ai/otari/commit/af9414ba8f4fda637d41125ef3eba2b73102526a))
- **database:** Ping a pooled connection only after it sat idle by [@daavoo](https://github.com/daavoo) ([`2e77ec5`](https://github.com/mozilla-ai/otari/commit/2e77ec5c63ae0ff26959beef0bd641dec949bcd5))
- **api:** Set the security headers from a pure ASGI middleware by [@daavoo](https://github.com/daavoo) ([`c3877ab`](https://github.com/mozilla-ai/otari/commit/c3877ab5e44b7a175a607a05968c09c7c42374c5))
- **usage:** Write absorbed rows beside the next attempt, and harden the batch writer by [@daavoo](https://github.com/daavoo) ([`5a3db2e`](https://github.com/mozilla-ai/otari/commit/5a3db2e2c181210a6061371014ddda3615a6cab0))
- **providers:** Reuse a provider's client across requests by [@daavoo](https://github.com/daavoo) ([`926e232`](https://github.com/mozilla-ai/otari/commit/926e232599c415857d39c930fb72d30b3a3956dd))
- **rate-limit:** Count a request's rules concurrently, its own before the deployment's by [@daavoo](https://github.com/daavoo) ([`215a93f`](https://github.com/mozilla-ai/otari/commit/215a93ff8b6acc7f9b8d7263161e78f913fc27a8))
- **pricing:** Price each model once per request by [@daavoo](https://github.com/daavoo) ([`68cb163`](https://github.com/mozilla-ai/otari/commit/68cb163a5c57a776966df9ab02de674b575c2013))
- **budgets:** Do less, and lock the shared ceiling for less time, per reservation by [@daavoo](https://github.com/daavoo) ([`c6bdeb1`](https://github.com/mozilla-ai/otari/commit/c6bdeb11930e45f5e1e291c52ddbd0eefbf59814))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.18.0...v0.19.0
## [0.18.0](https://github.com/mozilla-ai/otari/releases/tag/v0.18.0) - 2026-10-08



### Bug Fixes

- **vertexai:** Pass a configured instance's credentials to the genai client in [#2081](https://github.com/mozilla-ai/otari/pull/2081) by [@daavoo](https://github.com/daavoo) ([`b8f2bdb`](https://github.com/mozilla-ai/otari/commit/b8f2bdbb98693ad9f64a12bca4df619c60b8882d))
- **guardrails:** Read an empty cached command as a hit and drop wall-clock test budgets in [#2078](https://github.com/mozilla-ai/otari/pull/2078) by [@claude[bot]](https://github.com/claude[bot]) ([`dd4990e`](https://github.com/mozilla-ai/otari/commit/dd4990eb153e29405fa7b06aa11f0a39ca8f3e0c))
- **web:** Open table rows on a click that wobbles, and on Enter from anywhere in the row in [#2084](https://github.com/mozilla-ai/otari/pull/2084) by [@jigjigjig](https://github.com/jigjigjig) ([`f0eb2dc`](https://github.com/mozilla-ai/otari/commit/f0eb2dc82e3b0725752ccdd6ec0ccf3fb03c494d))
- **web:** Restore 'operates' in the organization members copy in [#2098](https://github.com/mozilla-ai/otari/pull/2098) by [@jigjigjig](https://github.com/jigjigjig) ([`aa0a637`](https://github.com/mozilla-ai/otari/commit/aa0a6377b9585af9da6f38afd539aac45b81cee7))
- **audio:** Keep the upload's file name and multi-part SDK content in [#2109](https://github.com/mozilla-ai/otari/pull/2109) by [@tbille](https://github.com/tbille) ([`4b9f363`](https://github.com/mozilla-ai/otari/commit/4b9f363d2d4ed02c75db7e598e3aa2d0a1241be4))
- **routing:** Answer a fallthrough every candidate rejects in the gateway's words in [#2102](https://github.com/mozilla-ai/otari/pull/2102) by [@peteski22](https://github.com/peteski22) ([`9720a28`](https://github.com/mozilla-ai/otari/commit/9720a28b247fe8ec502989c4285aa2740e8533fd))
- **catalog:** Group Bedrock inference profiles of one model as one model in [#2113](https://github.com/mozilla-ai/otari/pull/2113) by [@peteski22](https://github.com/peteski22) ([`39c46e4`](https://github.com/mozilla-ai/otari/commit/39c46e47edb5c9aaafe8d897a38fc18e075d0cdb))
- **catalog:** Strip only a region from a Bedrock profile's name in [#2116](https://github.com/mozilla-ai/otari/pull/2116) by [@peteski22](https://github.com/peteski22) ([`9b5e945`](https://github.com/mozilla-ai/otari/commit/9b5e945705d112353891be9e8827a8712aacc2a0))
- **providers:** Classify and redact Bedrock client errors in [#2100](https://github.com/mozilla-ai/otari/pull/2100) by [@peteski22](https://github.com/peteski22) ([`25b301d`](https://github.com/mozilla-ai/otari/commit/25b301d47bc2449b8fe722b1fb0339cfc43b1387))


### Features

- **responses:** Serve providers without a Responses API through chat completions in [#2045](https://github.com/mozilla-ai/otari/pull/2045) by [@daavoo](https://github.com/daavoo) ([`63e0a86`](https://github.com/mozilla-ai/otari/commit/63e0a86653d7a5beeeb7a472b7e4ece1345211bb))
- **routing:** Put the subagent recommender behind a port by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`ae597d4`](https://github.com/mozilla-ai/otari/commit/ae597d431b6c594b97e861e65c1c9e0568fb385f))
- **web:** Put OAuth first on sign-in and sign-up, and let a deployment turn passkeys off in [#2061](https://github.com/mozilla-ai/otari/pull/2061) by [@jigjigjig](https://github.com/jigjigjig) ([`8b69d4a`](https://github.com/mozilla-ai/otari/commit/8b69d4a8390500050231de7363a61f24085e1f46))
- **rerank:** Return the model in the rerank response in [#2083](https://github.com/mozilla-ai/otari/pull/2083) by [@tbille](https://github.com/tbille) ([`3de13b0`](https://github.com/mozilla-ai/otari/commit/3de13b0031651e810e53cd86349a972e140ef5e0))
- **any-search:** Add the any-search workspace package in [#2062](https://github.com/mozilla-ai/otari/pull/2062) by [@aittalam](https://github.com/aittalam) ([`1d6828c`](https://github.com/mozilla-ai/otari/commit/1d6828cf5fe23c8641e604a0d9c08ec4f0e6a158))
- **any-fetch:** Add the any-fetch workspace package in [#2064](https://github.com/mozilla-ai/otari/pull/2064) by [@aittalam](https://github.com/aittalam) ([`098e0e1`](https://github.com/mozilla-ai/otari/commit/098e0e1686d8eef6e4bf11a152060ad3f3d9f6c1))
- **hybrid:** Serve GET /models on a hybrid gateway from the control plane in [#2085](https://github.com/mozilla-ai/otari/pull/2085) by [@tbille](https://github.com/tbille) ([`37ec56d`](https://github.com/mozilla-ai/otari/commit/37ec56d6fb05b1c464112c24c351c0e6b713438b))
- **catalog:** Keep every offering of a catalog ID in order in [#2103](https://github.com/mozilla-ai/otari/pull/2103) by [@peteski22](https://github.com/peteski22) ([`9b4d78d`](https://github.com/mozilla-ai/otari/commit/9b4d78de95951ef364c2a32bfa65307987f331e1))
- **routing:** Fall back across a catalog ID's offerings in [#2105](https://github.com/mozilla-ai/otari/pull/2105) by [@peteski22](https://github.com/peteski22) ([`8b0c879`](https://github.com/mozilla-ai/otari/commit/8b0c879d4559a015be62bfb1cc82d79a584fd835))
- **web:** Describe a catalog ID's fallback plan in Activity in [#2106](https://github.com/mozilla-ai/otari/pull/2106) by [@peteski22](https://github.com/peteski22) ([`a30ff00`](https://github.com/mozilla-ai/otari/commit/a30ff00641a8f7d3b3d50f7675ca02dc12c684b1))
- **web:** Name each offering's model ID on the model page in [#2114](https://github.com/mozilla-ai/otari/pull/2114) by [@peteski22](https://github.com/peteski22) ([`81bc4d4`](https://github.com/mozilla-ai/otari/commit/81bc4d4ffc80aef6f4116f0f144675ab0409e769))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.17.0...v0.18.0
## [0.17.0](https://github.com/mozilla-ai/otari/releases/tag/v0.17.0) - 2026-10-07



### Bug Fixes

- **cli:** Run a user-level verifier that links to a script the user owns in [#2052](https://github.com/mozilla-ai/otari/pull/2052) by [@peteski22](https://github.com/peteski22) ([`afcc10f`](https://github.com/mozilla-ai/otari/commit/afcc10f50a2ad4a72a8e2b144f42fd425cbfab74))
- **catalog:** Read any known vendor from a dotted model id in [#2060](https://github.com/mozilla-ai/otari/pull/2060) by [@peteski22](https://github.com/peteski22) ([`a7b23d0`](https://github.com/mozilla-ai/otari/commit/a7b23d0f4abcd4ebd4deb38d7459ef51c82a9599))


### Features

- **usage:** Record request tags from metadata and query spend by them in [#2055](https://github.com/mozilla-ai/otari/pull/2055) by [@daavoo](https://github.com/daavoo) ([`93ad5f9`](https://github.com/mozilla-ai/otari/commit/93ad5f9a3738a05b1d59092aaf38233f78bf1754))
- **scripts:** Refuse listener defaults and add CodeRabbit review rules in [#2050](https://github.com/mozilla-ai/otari/pull/2050) by [@peteski22](https://github.com/peteski22) ([`b05d4f9`](https://github.com/mozilla-ai/otari/commit/b05d4f962cf23ca51da99a93024d1f39edcbc8fd))
- **routing:** Build the question that picks a subagent's model by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2fc8e58`](https://github.com/mozilla-ai/otari/commit/2fc8e582952b00007aa1dc7a8932aa10cc344be3))
- **routing:** Serve subagent model recommendations by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`7c86682`](https://github.com/mozilla-ai/otari/commit/7c866825285e6eb69089649c00d9b240fd121e22))
- **plugins:** Ship otari-router as a claude code plugin by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`630cd72`](https://github.com/mozilla-ai/otari/commit/630cd724109f224ba6e9764d181f3605f5e6dc83))
- **cli:** Let the judge cap be set, and report a judge it skips in [#2069](https://github.com/mozilla-ai/otari/pull/2069) by [@peteski22](https://github.com/peteski22) ([`e101fb4`](https://github.com/mozilla-ai/otari/commit/e101fb41ef2870949ea79055aceea63ea492e2c0))
- **cli:** Let a gate accept a guardrail warning it intends in [#2068](https://github.com/mozilla-ai/otari/pull/2068) by [@peteski22](https://github.com/peteski22) ([`b9c1b93`](https://github.com/mozilla-ai/otari/commit/b9c1b930db4c3408589f87949c452f296760e710))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.16.0...v0.17.0
## [0.16.0](https://github.com/mozilla-ai/otari/releases/tag/v0.16.0) - 2026-10-07



### Bug Fixes

- **tools:** Announce a failed gateway search to Responses callers as failed in [#1993](https://github.com/mozilla-ai/otari/pull/1993) by [@daavoo](https://github.com/daavoo) ([`56cf33d`](https://github.com/mozilla-ai/otari/commit/56cf33ddccf1552652e95e857f860b002439ac17))
- **search:** Admit rate limit rules after the gates, and apply per-model rules to search tools in [#1992](https://github.com/mozilla-ai/otari/pull/1992) by [@daavoo](https://github.com/daavoo) ([`f39ab05`](https://github.com/mozilla-ai/otari/commit/f39ab0564692e4e59277dd840760d6863e6dc2b6))
- **tools:** Mark a gateway-minted web_search_call so stripping it keeps the provider's own in [#1995](https://github.com/mozilla-ai/otari/pull/1995) by [@daavoo](https://github.com/daavoo) ([`d05ee2d`](https://github.com/mozilla-ai/otari/commit/d05ee2d2481df8b7da85d64cd5fb1b30377a049f))
- **migrations:** Chain the provider endpoints migration after the tpm default one in [#2005](https://github.com/mozilla-ai/otari/pull/2005) by [@daavoo](https://github.com/daavoo) ([`44cc910`](https://github.com/mozilla-ai/otari/commit/44cc910381dffe97ed31920109e558751ee84e5f))
- **tools:** List a Responses stream's items in its terminal response where the stream showed them in [#2001](https://github.com/mozilla-ai/otari/pull/2001) by [@daavoo](https://github.com/daavoo) ([`2786cc6`](https://github.com/mozilla-ai/otari/commit/2786cc629f9ea58470ee88b4296f173165bb61b9))
- **tools:** Keep tool errors out of the model and logs, and abandon MCP sessions on a failed request in [#2008](https://github.com/mozilla-ai/otari/pull/2008) by [@daavoo](https://github.com/daavoo) ([`cf0b7ef`](https://github.com/mozilla-ai/otari/commit/cf0b7efa03b2bc2791a0e25da26ec98e0ed33bae))
- **sandbox:** Stop rendering a non-file content block as a file named ? in [#2003](https://github.com/mozilla-ai/otari/pull/2003) by [@daavoo](https://github.com/daavoo) ([`4e2b2fe`](https://github.com/mozilla-ai/otari/commit/4e2b2fe7cee0c702125eaccdb8897901eec13162))
- **guardrails:** Stop a command gate from matching a heredoc body in [#2040](https://github.com/mozilla-ai/otari/pull/2040) by [@peteski22](https://github.com/peteski22) ([`e07c035`](https://github.com/mozilla-ai/otari/commit/e07c035630076f9c292d7e2788f919654e11b696))
- **responses:** Strip caller-supplied SDK headers and query params before dispatch in [#2034](https://github.com/mozilla-ai/otari/pull/2034) by [@claude[bot]](https://github.com/claude[bot]) ([`385ce35`](https://github.com/mozilla-ai/otari/commit/385ce3580e127a9b677fade9b459f7e772a7a570))
- **gateway:** Allow PUT through the CORS middleware in [#2044](https://github.com/mozilla-ai/otari/pull/2044) by [@Sharlie89](https://github.com/Sharlie89) ([`c96d2c5`](https://github.com/mozilla-ai/otari/commit/c96d2c52b70c181b3608e4e67cc6ae67fd536406))


### Features

- **service-keys:** Bill end users on search, and find them by your own id by [@daavoo](https://github.com/daavoo) ([`ae9be90`](https://github.com/mozilla-ai/otari/commit/ae9be900d23438807b79e5dca070c32c2a23ac9a))
- **chat:** Copy provider extras under provider_specific_fields in [#1996](https://github.com/mozilla-ai/otari/pull/1996) by [@daavoo](https://github.com/daavoo) ([`c561a09`](https://github.com/mozilla-ai/otari/commit/c561a09ed3cecdee89b652cad5ea6976a3631840))
- **rate-limit:** Admit a tpm limit on tokens used, as LiteLLM does in [#1999](https://github.com/mozilla-ai/otari/pull/1999) by [@daavoo](https://github.com/daavoo) ([`00c5710`](https://github.com/mozilla-ai/otari/commit/00c5710589492adb13fdb8ce4ec16c9aa2b3e09b))
- **rate-limit:** Count a tpm limit on the tokens used by default in [#2002](https://github.com/mozilla-ai/otari/pull/2002) by [@daavoo](https://github.com/daavoo) ([`8adf81f`](https://github.com/mozilla-ai/otari/commit/8adf81f5712ff2c7f3f3ab3ced999274cf4daff8))
- **providers:** Serve provider endpoints owned by a workspace or user in [#1589](https://github.com/mozilla-ai/otari/pull/1589) by [@daavoo](https://github.com/daavoo) ([`63237bd`](https://github.com/mozilla-ai/otari/commit/63237bd4423f091b1298bdaf0cd38fc591d63c5f))
- **budgets:** Limit each user on a budget per minute in [#2004](https://github.com/mozilla-ai/otari/pull/2004) by [@daavoo](https://github.com/daavoo) ([`9103606`](https://github.com/mozilla-ai/otari/commit/910360636631a0741b360323c71b07f6cd0b9373))
- **scripts:** Enforce the domain import rules 4 and 5 in the architecture check in [#1955](https://github.com/mozilla-ai/otari/pull/1955) by [@peteski22](https://github.com/peteski22) ([`a29f863`](https://github.com/mozilla-ai/otari/commit/a29f8635014a209cb5036d1123e0f5873e7eaa7c))
- **scripts:** Refuse old-layout modules, mode branches and second table writers in [#2041](https://github.com/mozilla-ai/otari/pull/2041) by [@peteski22](https://github.com/peteski22) ([`5a808ec`](https://github.com/mozilla-ai/otari/commit/5a808ecc056fcdeaed070c4a48f3e7adeb974dec))
- **cli:** Run the agent guardrails against every pull request in [#2043](https://github.com/mozilla-ai/otari/pull/2043) by [@peteski22](https://github.com/peteski22) ([`c3335ff`](https://github.com/mozilla-ai/otari/commit/c3335ffc3771261d2831d8ead04454c313d49b2a))
- **service-keys:** Let one key start end users on several budgets in [#2014](https://github.com/mozilla-ai/otari/pull/2014) by [@daavoo](https://github.com/daavoo) ([`2c11766`](https://github.com/mozilla-ai/otari/commit/2c1176679859eac3e2e0d7de83b2706de39a31bc))
- **tools:** Let an organization search with its own web search key in [#2015](https://github.com/mozilla-ai/otari/pull/2015) by [@daavoo](https://github.com/daavoo) ([`ebf58d5`](https://github.com/mozilla-ai/otari/commit/ebf58d5efe469eb701836cb8c7d993b76f12ac32))



### New Contributors

- [@mgauz01](https://github.com/mgauz01) made their first contribution in [#1824](https://github.com/mozilla-ai/otari/pull/1824)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.15.0...v0.16.0
## [0.15.0](https://github.com/mozilla-ai/otari/releases/tag/v0.15.0) - 2026-10-06



### Bug Fixes

- **dashboard:** Suggest organization-key models in the policy form in [#1860](https://github.com/mozilla-ai/otari/pull/1860) by [@tbille](https://github.com/tbille) ([`1af73d5`](https://github.com/mozilla-ai/otari/commit/1af73d5ad73da7190f5fd668a2f59506e12a12d2))
- **railway:** Set PORT so the healthcheck probes port 8000 by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`91622b2`](https://github.com/mozilla-ai/otari/commit/91622b24120354c6af4e1d8ebb81c870382f8363))
- **hybrid:** Envelope a control-plane tool-resolve refusal in the route's format in [#1770](https://github.com/mozilla-ai/otari/pull/1770) by [@AloysJehwin](https://github.com/AloysJehwin) ([`ed09e4c`](https://github.com/mozilla-ai/otari/commit/ed09e4c807569efbc691a98f3086195731ae7569))
- **tools:** Close an MCP client pool in the task that opened its sessions in [#1825](https://github.com/mozilla-ai/otari/pull/1825) by [@peteski22](https://github.com/peteski22) ([`8e327f9`](https://github.com/mozilla-ai/otari/commit/8e327f951846a7e6d72bbd871aaf65a0c199c61d))
- **inference:** Keep a failed tool backend close out of a finished stream in [#1826](https://github.com/mozilla-ai/otari/pull/1826) by [@peteski22](https://github.com/peteski22) ([`3ae88b4`](https://github.com/mozilla-ai/otari/commit/3ae88b419cd2e6e22a7b0aab0d4f83c3bffc386f))
- **hybrid:** Give a workspace's code execution policy one meaning on both planes in [#1841](https://github.com/mozilla-ai/otari/pull/1841) by [@peteski22](https://github.com/peteski22) ([`20c00ab`](https://github.com/mozilla-ai/otari/commit/20c00ab4ad1e612ba843b3c4de5a75f9f23c7656))
- **tools:** Read a web search domain list with one rule for every source in [#1840](https://github.com/mozilla-ai/otari/pull/1840) by [@peteski22](https://github.com/peteski22) ([`8113a45`](https://github.com/mozilla-ai/otari/commit/8113a4578ce05d2907bad58a256c05995befef2f))
- **gateway:** Mask a credential nested inside a free-form settings dict in [#1129](https://github.com/mozilla-ai/otari/pull/1129) by [@L4XB](https://github.com/L4XB) ([`1494cd4`](https://github.com/mozilla-ai/otari/commit/1494cd49d967721958fc4593cf50fcb4a0840f4f))
- **catalog:** Filter and paginate model lists on the server in [#1877](https://github.com/mozilla-ai/otari/pull/1877) by [@arnavp27](https://github.com/arnavp27) ([`e8b6522`](https://github.com/mozilla-ai/otari/commit/e8b652221ca916d67df87a3137b860a9045278ba))
- **catalog:** Name a model's vendor from models.dev's canonical id by [@daavoo](https://github.com/daavoo) ([`81a5663`](https://github.com/mozilla-ai/otari/commit/81a56636923903f8a2c89b8edc234d6dfaa5acc3))
- **catalog:** Let an unknown canonical org name a vendor only as a last resort in [#1889](https://github.com/mozilla-ai/otari/pull/1889) by [@daavoo](https://github.com/daavoo) ([`ec05469`](https://github.com/mozilla-ai/otari/commit/ec05469f7229c664754c286af2d6e49aa89606f1))
- **files:** Only a stored provider file spends an allowance, and make the copy deadline tunable by [@daavoo](https://github.com/daavoo) ([`75d2212`](https://github.com/mozilla-ai/otari/commit/75d2212c05484b3754c1ee5a9d44de9fdee7d48c))
- **files:** An empty provider file does not spend a copy slot in [#1526](https://github.com/mozilla-ai/otari/pull/1526) by [@daavoo](https://github.com/daavoo) ([`ae3d397`](https://github.com/mozilla-ai/otari/commit/ae3d39749c3cb16dcdfea877ca89488b68160424))
- **gateway:** Pin a re-encryption to the ciphertext it read by [@L4XB](https://github.com/L4XB) ([`aab94f7`](https://github.com/mozilla-ai/otari/commit/aab94f70f7eb898138d57da3208be777d176e769))
- **gateway:** Let the overlay refresh repopulate what it loads by [@L4XB](https://github.com/L4XB) ([`a9cc046`](https://github.com/mozilla-ai/otari/commit/a9cc0467ef0302c55f7465f9f60652c0f3718b67))
- **gateway:** Bring the re-encryption version check up to date with main by [@daavoo](https://github.com/daavoo) ([`f0e7f7f`](https://github.com/mozilla-ai/otari/commit/f0e7f7fa00f236d6dd6a98769f8b9760c91a29da))
- **cli:** Redact database URL password in migrate and init-db output by [@AloysJehwin](https://github.com/AloysJehwin) ([`7274d2d`](https://github.com/mozilla-ai/otari/commit/7274d2d88d04f1df6beb9cc5358c247b03e2e049))
- **cli:** Mask query-string credentials and survive malformed database URLs in [#942](https://github.com/mozilla-ai/otari/pull/942) by [@daavoo](https://github.com/daavoo) ([`5907e89`](https://github.com/mozilla-ai/otari/commit/5907e89c1cb52630c671284f7c87635db9eaa7b2))
- **otel:** Adapt context propagation to current main in [#629](https://github.com/mozilla-ai/otari/pull/629) by [@daavoo](https://github.com/daavoo) ([`acf1367`](https://github.com/mozilla-ai/otari/commit/acf1367f33c5ac96951e487bc9e98013299ebac8))
- **dashboard:** Treat a failed operator read the same everywhere in [#1901](https://github.com/mozilla-ai/otari/pull/1901) by [@daavoo](https://github.com/daavoo) ([`b85b941`](https://github.com/mozilla-ai/otari/commit/b85b9415bd5f734d17bbc0d317d1b6ebebdd0065))
- **decisions:** Log budget refusals, reject negative provider cost, refuse redirects by [@daavoo](https://github.com/daavoo) ([`ff79738`](https://github.com/mozilla-ai/otari/commit/ff797382f052beb157013d2e7e440ff8ceb6f6ea))
- **decisions:** Hold a token estimate against the budget's token limit in [#1898](https://github.com/mozilla-ai/otari/pull/1898) by [@daavoo](https://github.com/daavoo) ([`0cd7d24`](https://github.com/mozilla-ai/otari/commit/0cd7d24d17486e5d747584e4f17f351ba5a39bff))
- **rate-limit:** Settle and release on the store that issued the handle or lease by [@daavoo](https://github.com/daavoo) ([`fa600cc`](https://github.com/mozilla-ai/otari/commit/fa600ccba86f94d22e08dedbb805b21cada8d350))
- **rate-limit:** Drop in-memory lease keys whose leases all ran out in [#1896](https://github.com/mozilla-ai/otari/pull/1896) by [@daavoo](https://github.com/daavoo) ([`9a56a34`](https://github.com/mozilla-ai/otari/commit/9a56a34dcec10b82d06e74382b6ba1220a03ff2e))
- **budgets:** Refuse deleting an organization's budget on the deployment route by [@daavoo](https://github.com/daavoo) ([`6d351a6`](https://github.com/mozilla-ai/otari/commit/6d351a6eaf2aa1a8254129ffda6a3b288a3c3a3f))
- **budgets:** Clear reset history when an organization deletes its budget by [@daavoo](https://github.com/daavoo) ([`f034e1d`](https://github.com/mozilla-ai/otari/commit/f034e1dfdfef43cc42b37b3bcd1353cea3a96988))
- **budgets:** Wrap SQLModel columns in col() for mypy in [#1897](https://github.com/mozilla-ai/otari/pull/1897) by [@daavoo](https://github.com/daavoo) ([`7d396b0`](https://github.com/mozilla-ai/otari/commit/7d396b0c85dcf54fc5251cc409734da6f664e939))
- **messages:** Name an upstream overload in the mid-stream error event in [#1903](https://github.com/mozilla-ai/otari/pull/1903) by [@daavoo](https://github.com/daavoo) ([`d0d150d`](https://github.com/mozilla-ai/otari/commit/d0d150d9f0fa2db6d5d9875aace8915b0c9476a2))
- **rate-limit:** Settle token estimates on every refusal and failure, refuse rules in hybrid mode in [#1906](https://github.com/mozilla-ai/otari/pull/1906) by [@daavoo](https://github.com/daavoo) ([`441db1c`](https://github.com/mozilla-ai/otari/commit/441db1c7c3cd751b5f75d404ed07bed2fdb4d0c3))
- **rate-limit:** Show the rate limit rules beside the rate limiting settings by [@daavoo](https://github.com/daavoo) ([`41e435f`](https://github.com/mozilla-ai/otari/commit/41e435f8d37790de417d2687673e126271595a4b))
- **rate-limit:** Name the limit a refused request hit by [@daavoo](https://github.com/daavoo) ([`7e21ac4`](https://github.com/mozilla-ai/otari/commit/7e21ac41a934e266642e5dbfb7bc49804b079742))
- **rate-limit:** Mount the rule dialogs on open, hide the rules on hosted, refuse a limitless update with 422 in [#1907](https://github.com/mozilla-ai/otari/pull/1907) by [@daavoo](https://github.com/daavoo) ([`67b8f6e`](https://github.com/mozilla-ai/otari/commit/67b8f6e6da4c3f71891ec50672f477da4efba80c))
- **bedrock:** Honor AWS_REGION for client region in [#1754](https://github.com/mozilla-ai/otari/pull/1754) by [@mikemikimike](https://github.com/mikemikimike) ([`10244a0`](https://github.com/mozilla-ai/otari/commit/10244a06498893336f3a9bb57c664788b7cdeec9))
- **tools:** Refuse a disjoint web search allow-list with one detail in [#1842](https://github.com/mozilla-ai/otari/pull/1842) by [@peteski22](https://github.com/peteski22) ([`613bdfd`](https://github.com/mozilla-ai/otari/commit/613bdfdc46610455cf97a6406a5a21c891108bd2))
- **usage:** Capture provider-reported latency for Groq and Ollama in [#1117](https://github.com/mozilla-ai/otari/pull/1117) by [@AmirF194](https://github.com/AmirF194) ([`756dc47`](https://github.com/mozilla-ai/otari/commit/756dc4757f9504f6ee1c6ed478d9864053822402))
- **tools:** Read a request's web search domains as a workspace's policy reads them by [@daavoo](https://github.com/daavoo) ([`9a6a369`](https://github.com/mozilla-ai/otari/commit/9a6a369c97b50adeffd0cc0a88edb5589278070b))
- **usage:** Keep provider extras through streamed usage merging in [#1937](https://github.com/mozilla-ai/otari/pull/1937) by [@daavoo](https://github.com/daavoo) ([`e625e0b`](https://github.com/mozilla-ai/otari/commit/e625e0b94fb3511b118a2b02aab1a8f8fe2db65f))
- **control-plane:** Answer bad peer responses with a 502 and bound its Retry-After in [#1950](https://github.com/mozilla-ai/otari/pull/1950) by [@peteski22](https://github.com/peteski22) ([`3022dd6`](https://github.com/mozilla-ai/otari/commit/3022dd6b5abe0fe966c3ae6e111979a965e29f9f))
- **rate-limit:** Split a model at its first delimiter, and show a spill across a page boundary by [@daavoo](https://github.com/daavoo) ([`0080408`](https://github.com/mozilla-ai/otari/commit/0080408c1d687bafccaa7a8d9e5e0cfb3f2130be))
- **rate-limit:** Admit a model before preparing it, and tidy what a spill reports by [@daavoo](https://github.com/daavoo) ([`19d5e39`](https://github.com/mozilla-ai/otari/commit/19d5e398e74bdd20e8527ac4e1969dad21c25cb7))
- **rate-limit:** Give back a model's admission on every early exit in [#1948](https://github.com/mozilla-ai/otari/pull/1948) by [@daavoo](https://github.com/daavoo) ([`e3b2d53`](https://github.com/mozilla-ai/otari/commit/e3b2d53650aa2b1bba5398f0411c2bfcadeaffe9))
- **config:** Treat a blank master key as unset and forward OTARI_MASTER_KEY in Compose in [#1958](https://github.com/mozilla-ai/otari/pull/1958) by [@themattharris](https://github.com/themattharris) ([`0443ae8`](https://github.com/mozilla-ai/otari/commit/0443ae82af5d4afffa3679ab6a5308ed33e3a1a3))
- **files:** Start with files off when the backend cannot be built in [#1970](https://github.com/mozilla-ai/otari/pull/1970) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`febccc7`](https://github.com/mozilla-ai/otari/commit/febccc7b5ac5c5a0bd6e41f8b3e09525091b20e3))
- **files:** Extract uploaded non-pdf documents for pdf-capable models in [#1972](https://github.com/mozilla-ai/otari/pull/1972) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`bdc3187`](https://github.com/mozilla-ai/otari/commit/bdc318708025cd7bac1e07b6a1a6bdbed23e871e))
- **pipeline:** Map status-less InvalidRequestError to HTTP 400 in [#1006](https://github.com/mozilla-ai/otari/pull/1006) by [@AloysJehwin](https://github.com/AloysJehwin) ([`b0fb9f4`](https://github.com/mozilla-ai/otari/commit/b0fb9f4b6f431225ac3346ff1bec1f253b13ec8d))
- **auth:** Background verification and reset mail sends off the request path in [#999](https://github.com/mozilla-ai/otari/pull/999) by [@AmirF194](https://github.com/AmirF194) ([`111024c`](https://github.com/mozilla-ai/otari/commit/111024c732fed6df0e4ae238b9ff8f1ed871a340))
- **cli:** Report a real --version, and drop the hook's unused gateway path in [#1873](https://github.com/mozilla-ai/otari/pull/1873) by [@agpituk](https://github.com/agpituk) ([`eb50379`](https://github.com/mozilla-ai/otari/commit/eb5037921c47c0f8de1c912b02cfc47d350cec1b))
- **tools:** Release the reservation when a tools domain error escapes admission in [#1962](https://github.com/mozilla-ai/otari/pull/1962) by [@daavoo](https://github.com/daavoo) ([`1e93877`](https://github.com/mozilla-ai/otari/commit/1e9387768d6e1fd6f3387300bbab0f034d6a5907))
- **dashboard:** Let apifetch send a form body by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`d34a935`](https://github.com/mozilla-ai/otari/commit/d34a9351a533a87f2fc71dfb8de6c6205c551f49))
- **auth:** Answer an OAuth sign-in with the deployment's own signup posture in [#1964](https://github.com/mozilla-ai/otari/pull/1964) by [@agpituk](https://github.com/agpituk) ([`cb97866`](https://github.com/mozilla-ai/otari/commit/cb97866cb1ae0490a4d8dfbab41a8b14cbe949d8))


### Features

- **usage:** Record reasoning tokens on each request by [@daavoo](https://github.com/daavoo) ([`aa74038`](https://github.com/mozilla-ai/otari/commit/aa7403864bc7eab1be1d24dcb25afc126273aa13))
- **dashboard:** Show reasoning tokens in the request detail in [#1846](https://github.com/mozilla-ai/otari/pull/1846) by [@daavoo](https://github.com/daavoo) ([`9f5248e`](https://github.com/mozilla-ai/otari/commit/9f5248e1c9b926e5fa971c6721b8ca706d621e01))
- **policy-checks:** Dogfood a lint and typecheck gate for Python changes in [#1289](https://github.com/mozilla-ai/otari/pull/1289) by [@agpituk](https://github.com/agpituk) ([`ca98e8d`](https://github.com/mozilla-ai/otari/commit/ca98e8d87544d937331030fb6f0a667e94a08b6a))
- **sdk:** Type Batch API responses in full client generation in [#946](https://github.com/mozilla-ai/otari/pull/946) by [@Ovvomii](https://github.com/Ovvomii) ([`b3385c4`](https://github.com/mozilla-ai/otari/commit/b3385c4e4d79e3a1c8ec8d1052ad67bf0c19b8bc))
- **config:** Let operators trust their ingress proxy by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`d48036d`](https://github.com/mozilla-ai/otari/commit/d48036d58bb4e3b924f25955e46d3aef26184c12))
- **railway:** Trust the ingress proxy for client addresses in [#1865](https://github.com/mozilla-ai/otari/pull/1865) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`75e457c`](https://github.com/mozilla-ai/otari/commit/75e457c7521bdbf47ee551bd8cf3cf1f56c33c46))
- **railway:** Pin the template image to a release by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`d1e5894`](https://github.com/mozilla-ai/otari/commit/d1e58940f973d8c4b696900ec08fb9fee34c90bd))
- **budgets:** Bill a service key's end users under budgets of their own by [@daavoo](https://github.com/daavoo) ([`dda3f40`](https://github.com/mozilla-ai/otari/commit/dda3f407a3cf78e7059ce2911b093c02f8dccd5d))
- **rate-limit:** Count rate_limit_rpm in a store every replica can share in [#1892](https://github.com/mozilla-ai/otari/pull/1892) by [@daavoo](https://github.com/daavoo) ([`a0694a2`](https://github.com/mozilla-ai/otari/commit/a0694a2c9e96b10f320776ba6e32e2045ea5e9f4))
- **otel:** Add otel context propagation by [@javiermtorres](https://github.com/javiermtorres) ([`9207201`](https://github.com/mozilla-ai/otari/commit/9207201850bc36fa962d6c423f30ce771d44e54e))
- **usage:** Record pricing provenance when the gateway settles a request in [#1899](https://github.com/mozilla-ai/otari/pull/1899) by [@daavoo](https://github.com/daavoo) ([`d6d4beb`](https://github.com/mozilla-ai/otari/commit/d6d4beb8e9b62db5e9c8e8acfa9b73a4b6986da5))
- **decisions:** Add POST /api/v1/decisions for TypeSafe-compatible decision models by [@daavoo](https://github.com/daavoo) ([`b63015a`](https://github.com/mozilla-ai/otari/commit/b63015a2d981814deb6d9a266431784bf6628015))
- **rate-limit:** Give the rate-limit store costs, settlement and concurrency slots by [@daavoo](https://github.com/daavoo) ([`0e7f219`](https://github.com/mozilla-ai/otari/commit/0e7f219bcd199c4ac4dc1b0641a21510dbd6176b))
- **usage:** Report the cost of failed or interrupted requests in [#1828](https://github.com/mozilla-ai/otari/pull/1828) by [@daavoo](https://github.com/daavoo) ([`a4dfb2e`](https://github.com/mozilla-ai/otari/commit/a4dfb2ed9828e463c3e2d1b0294cb673de4ddd5f))
- **rate-limit:** Limit requests, tokens and concurrency per deployment, key or user by [@daavoo](https://github.com/daavoo) ([`89466bc`](https://github.com/mozilla-ai/otari/commit/89466bc42c0de32b840526f0d5731997a0c50c7f))
- **rate-limit:** Manage rate limit rules from the dashboard by [@daavoo](https://github.com/daavoo) ([`45da17c`](https://github.com/mozilla-ai/otari/commit/45da17c0ed039b33294da2be47c69bba2f636ef4))
- **railway:** Probe readiness in the template healthcheck by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`fe0e1af`](https://github.com/mozilla-ai/otari/commit/fe0e1af4b3d7a18d0b994d9640fd03dfbf8e311c))
- **railway:** Wire otari_public_base_url to the railway domain in [#1942](https://github.com/mozilla-ai/otari/pull/1942) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`632c84f`](https://github.com/mozilla-ai/otari/commit/632c84fd295ea621099732058abf5b8069631857))
- **rate-limit:** Spill to the next model when a per-model rate limit is full by [@daavoo](https://github.com/daavoo) ([`7a0c8cc`](https://github.com/mozilla-ai/otari/commit/7a0c8cc25e3291c131dace31b610ab5fd1772260))
- **railway:** Keep uploaded files in a railway bucket by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`638ba34`](https://github.com/mozilla-ai/otari/commit/638ba34440bb5fe4aefe359209becd2addc38c34))
- **playground:** Upload, list and delete files from a dashboard session by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`60c2554`](https://github.com/mozilla-ai/otari/commit/60c2554cad1368df1dbde899d35ee3a1a14ee37d))
- **playground:** Keep each saved turn's attachments by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`c6b6cc3`](https://github.com/mozilla-ai/otari/commit/c6b6cc38fd734273bba8ffa8fcd8f6a42b260ef4))
- **dashboard:** Attach files to playground messages by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`96d69aa`](https://github.com/mozilla-ai/otari/commit/96d69aa6b4b449706f088f755ee198aef6acdfcd))
- **dashboard:** List, reuse and delete uploaded files in the playground in [#1975](https://github.com/mozilla-ai/otari/pull/1975) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`94e1e32`](https://github.com/mozilla-ai/otari/commit/94e1e3275205647777adb97c614ca2e9d715a050))
- **errors:** Send a stable code with every refusal a client acts on in [#1984](https://github.com/mozilla-ai/otari/pull/1984) by [@daavoo](https://github.com/daavoo) ([`472e97b`](https://github.com/mozilla-ai/otari/commit/472e97b940c60925436e4df707e3cd5b0d50e0b3))


### Maintenance

- **BREAKING:** **tenancy:** Inject the OAuth identity adapter's collaborators in [#1986](https://github.com/mozilla-ai/otari/pull/1986) by [@peteski22](https://github.com/peteski22) ([`ce93591`](https://github.com/mozilla-ai/otari/commit/ce93591fa96aeb21117e032cfd9755603704dd05))


### Security

- **dashboard:** Patch vulnerable web/ dependencies and audit the lockfile in CI in [#1876](https://github.com/mozilla-ai/otari/pull/1876) by [@daavoo](https://github.com/daavoo) ([`f1ab9f5`](https://github.com/mozilla-ai/otari/commit/f1ab9f5c6e93e12e0a43253a7f6229d6b0c6d647))



### New Contributors

- [@claude[bot]](https://github.com/claude[bot]) made their first contribution in [#1969](https://github.com/mozilla-ai/otari/pull/1969)
- [@github-actions[bot]](https://github.com/github-actions[bot]) made their first contribution in [#1967](https://github.com/mozilla-ai/otari/pull/1967)
- [@themattharris](https://github.com/themattharris) made their first contribution in [#1958](https://github.com/mozilla-ai/otari/pull/1958)
- [@arnavp27](https://github.com/arnavp27) made their first contribution in [#1877](https://github.com/mozilla-ai/otari/pull/1877)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.14.1...v0.15.0
## [0.14.1](https://github.com/mozilla-ai/otari/releases/tag/v0.14.1) - 2026-10-01



### Bug Fixes

- **auth:** Refuse signup on a verified identity by [@peteski22](https://github.com/peteski22) ([`dd22d23`](https://github.com/mozilla-ai/otari/commit/dd22d23c29e0e8116dc7025ed68810c376afece9))
- **auth:** Drop an unproven password when a provider verifies the address by [@peteski22](https://github.com/peteski22) ([`a5e8444`](https://github.com/mozilla-ai/otari/commit/a5e844489fcb8ef3213ac5d384e4b2beabc74353))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.14.0...v0.14.1
## [0.14.0](https://github.com/mozilla-ai/otari/releases/tag/v0.14.0) - 2026-10-01



### Bug Fixes

- **files:** Record an upload before its bytes are written in [#1756](https://github.com/mozilla-ai/otari/pull/1756) by [@peteski22](https://github.com/peteski22) ([`64930e4`](https://github.com/mozilla-ai/otari/commit/64930e402585ad2964673f19e523ac1e877af36b))
- **files:** Record a produced file before its bytes are written in [#1757](https://github.com/mozilla-ai/otari/pull/1757) by [@peteski22](https://github.com/peteski22) ([`3394947`](https://github.com/mozilla-ai/otari/commit/3394947efefc6223113315a779b73f54478ccd26))
- **web:** Render clickable radio controls in filter rail by [@claude](https://github.com/claude) ([`269ca52`](https://github.com/mozilla-ai/otari/commit/269ca52380b66f6922d6f0a5ed72187d7590bc1b))
- **dashboard:** Keep RadioVisual private to RadioGroup by [@daavoo](https://github.com/daavoo) ([`95474ea`](https://github.com/mozilla-ai/otari/commit/95474ea95a4d455cd20e3e15ac2c97226709d604))
- **dashboard:** Build RadioGroup options from RadioField and RadioButton in [#1576](https://github.com/mozilla-ai/otari/pull/1576) by [@daavoo](https://github.com/daavoo) ([`b0e0052`](https://github.com/mozilla-ai/otari/commit/b0e00522e6deaae4137c0de749c9a329b3bc5b71))
- **ci:** Give the SDK regeneration PR a conventional-commit subject in [#1733](https://github.com/mozilla-ai/otari/pull/1733) by [@peteski22](https://github.com/peteski22) ([`8bf18fd`](https://github.com/mozilla-ai/otari/commit/8bf18fdde60cec398ecee6033fb8bb26e656843d))
- **sandbox:** Stop handing the caller's token to the control plane in [#1739](https://github.com/mozilla-ai/otari/pull/1739) by [@peteski22](https://github.com/peteski22) ([`2cdbb53`](https://github.com/mozilla-ai/otari/commit/2cdbb53c8f3b3084ca66ca5661f5d3aa9e0d48d9))
- **BREAKING:** **tools:** Apply a workspace's web search limits as a ceiling in hybrid in [#1787](https://github.com/mozilla-ai/otari/pull/1787) by [@peteski22](https://github.com/peteski22) ([`68e8544`](https://github.com/mozilla-ai/otari/commit/68e8544302868b7b0e3d66d537fa86677fb13a9d))
- **hook:** Show a judge gate the files a change adds in [#1800](https://github.com/mozilla-ai/otari/pull/1800) by [@agpituk](https://github.com/agpituk) ([`c4fc6a2`](https://github.com/mozilla-ai/otari/commit/c4fc6a299a2cce8aeb5117d4cdc0142c81564d46))
- **inference:** Count request-shaping headers toward an idempotency key's request by [@claude](https://github.com/claude) ([`2e487fa`](https://github.com/mozilla-ai/otari/commit/2e487fadfba4dcf8ba73a9717ea051fc04c29510))
- **inference:** Renew an idempotency claim while its request runs by [@claude](https://github.com/claude) ([`5e5c301`](https://github.com/mozilla-ai/otari/commit/5e5c3018191b9585f3f2e2c7555435262d725a18))
- **inference:** Free a running idempotency claim only when its lease lapses by [@claude](https://github.com/claude) ([`8a8b4b9`](https://github.com/mozilla-ai/otari/commit/8a8b4b9ab28d9c521c175fb7e216194b26d55a62))
- **inference:** Keep an idempotency claim alive after any renewal error by [@peteski22](https://github.com/peteski22) ([`4759a42`](https://github.com/mozilla-ai/otari/commit/4759a4282092f61fd03f0780602b18f3542becbd))
- **inference:** Refuse an unknown or blocked user before an idempotent replay by [@peteski22](https://github.com/peteski22) ([`451139e`](https://github.com/mozilla-ai/otari/commit/451139ef874dc1eee69fa37b6d79dd5ca172d991))
- **inference:** Back off exponentially while a retry waits for its key by [@peteski22](https://github.com/peteski22) ([`3c009d5`](https://github.com/mozilla-ai/otari/commit/3c009d5fa6ea9ee5bd753cd01763a6244d45e4a8))
- **inference:** Time idempotency leases by the database clock by [@peteski22](https://github.com/peteski22) ([`0e55c3e`](https://github.com/mozilla-ai/otari/commit/0e55c3e6edd9dcca5aabb963f05db0eca6b5a699))
- **inference:** Keep sweeping idempotency records while the header is off by [@peteski22](https://github.com/peteski22) ([`42721db`](https://github.com/mozilla-ai/otari/commit/42721dba249f5e0b03a5bc906a1a769ffb953e9c))
- **inference:** Keep renewing an idempotency claim until its response is stored by [@peteski22](https://github.com/peteski22) ([`efafbd5`](https://github.com/mozilla-ai/otari/commit/efafbd5857d1e65ab3a08d78d7c773ab8691c782))
- **inference:** Retry a failed idempotency renewal before the lease runs out by [@peteski22](https://github.com/peteski22) ([`680dbdd`](https://github.com/mozilla-ai/otari/commit/680dbdd96602fac9d4708f6fb63d103326d3688f))
- **inference:** Never let an idempotency store error fail a paid response by [@peteski22](https://github.com/peteski22) ([`57db096`](https://github.com/mozilla-ai/otari/commit/57db096c0a43ca72d18cfd2177837b27eab2da7b))
- **inference:** Read the database clock when asked, not at transaction start by [@peteski22](https://github.com/peteski22) ([`5a7bc35`](https://github.com/mozilla-ai/otari/commit/5a7bc35ad244f8d3960c08977b8bd90165fce76e))
- **inference:** Bound each idempotency sweep and keep replicas apart by [@peteski22](https://github.com/peteski22) ([`a07fc33`](https://github.com/mozilla-ai/otari/commit/a07fc330213777b2a85aaad5de11e56f46fe05ec))
- **inference:** Drain every expired idempotency record in each sweep by [@peteski22](https://github.com/peteski22) ([`0bf1b5f`](https://github.com/mozilla-ai/otari/commit/0bf1b5f6ec49c55bcde1c18afea483a51a174ec2))
- **inference:** Count routing headers toward an idempotent request by [@peteski22](https://github.com/peteski22) ([`dbdb6ee`](https://github.com/mozilla-ai/otari/commit/dbdb6eedce95b4c28ebbf9012d8dabc9844e2a79))
- **inference:** Count every value of a repeated header toward an idempotent request by [@peteski22](https://github.com/peteski22) ([`3688f32`](https://github.com/mozilla-ai/otari/commit/3688f3268f9b03e2548d8939a77fc6e4412463fb))
- **inference:** Repeat the guardrail verdict on an idempotent replay by [@peteski22](https://github.com/peteski22) ([`5d72c16`](https://github.com/mozilla-ai/otari/commit/5d72c1670398d8822f4585156f18d0c0eb75cd79))
- **inference:** Pass on a request's cancellation while its claim renewal stops by [@peteski22](https://github.com/peteski22) ([`ace57ab`](https://github.com/mozilla-ai/otari/commit/ace57ab6b5fb1a75c38e3bde2d0884e37d453268))
- **inference:** Take over only an idempotency claim that is unchanged since it was read in [#1771](https://github.com/mozilla-ai/otari/pull/1771) by [@peteski22](https://github.com/peteski22) ([`8e11b9c`](https://github.com/mozilla-ai/otari/commit/8e11b9c8c2eeaa0ad01c25d0f6412e0a2f2fea15))
- **gateway:** Turn in-product feedback off by default until the intake delivers in [#1810](https://github.com/mozilla-ai/otari/pull/1810) by [@jigjigjig](https://github.com/jigjigjig) ([`12b62d2`](https://github.com/mozilla-ai/otari/commit/12b62d20b6e20727e40e09e0952330f0b75b9289))
- **files:** Make a copy again when the provider dropped it early in [#1830](https://github.com/mozilla-ai/otari/pull/1830) by [@peteski22](https://github.com/peteski22) ([`fb6f167`](https://github.com/mozilla-ai/otari/commit/fb6f1672499119123fbac7927a6027f7864d365a))


### Features

- **inference:** Honor Idempotency-Key on non-streaming completions by [@claude](https://github.com/claude) ([`90f2986`](https://github.com/mozilla-ai/otari/commit/90f2986a3ff869d582e9960e06f520b9009ba7e1))
- **inference:** Encrypt stored idempotent responses with OTARI_SECRET_KEY by [@claude](https://github.com/claude) ([`1592fea`](https://github.com/mozilla-ai/otari/commit/1592fea1a8e7875501755bf266653262637cfbd8))
- **inference:** Answer a retry of a running idempotent request with 409 at once by [@peteski22](https://github.com/peteski22) ([`928575c`](https://github.com/mozilla-ai/otari/commit/928575c4e2fdaf58f690f2b00146c99ef935d4bc))
- **hook:** Compose user-level guardrails from ~/.otari in [#1804](https://github.com/mozilla-ai/otari/pull/1804) by [@peteski22](https://github.com/peteski22) ([`a80e0b2`](https://github.com/mozilla-ai/otari/commit/a80e0b2bbbb164b3e9907af229d70cac2d86afec))
- **BREAKING:** **files:** Give the provider's own code execution the files a request attaches in [#1666](https://github.com/mozilla-ai/otari/pull/1666) by [@peteski22](https://github.com/peteski22) ([`4b80994`](https://github.com/mozilla-ai/otari/commit/4b8099497fb6d7616ec21cd0556ad49eca5e0066))


### Maintenance

- **BREAKING:** **files:** Allocate a storage reference before writing bytes in [#1755](https://github.com/mozilla-ai/otari/pull/1755) by [@peteski22](https://github.com/peteski22) ([`14f9fcc`](https://github.com/mozilla-ai/otari/commit/14f9fcc91a3c951e3096940a7a2a3d99566c9782))
- **BREAKING:** **metrics:** Make prometheus-client an optional extra in [#1235](https://github.com/mozilla-ai/otari/pull/1235) by [@daavoo](https://github.com/daavoo) ([`34ae4a8`](https://github.com/mozilla-ai/otari/commit/34ae4a82dd9dd30f14c6179f2f24baa8f1a66bb5))


### Performance

- **inference:** Delete expired idempotency records in bounded batches by [@peteski22](https://github.com/peteski22) ([`b2a36fe`](https://github.com/mozilla-ai/otari/commit/b2a36fe46e039c684e658ec1de5f5a48e88f48c1))



### New Contributors


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.13.0...v0.14.0
## [0.13.0](https://github.com/mozilla-ai/otari/releases/tag/v0.13.0) - 2026-09-29



### Bug Fixes

- **dashboard:** List every provider in the add-provider picker in [#1784](https://github.com/mozilla-ai/otari/pull/1784) by [@tbille](https://github.com/tbille) ([`adf42c2`](https://github.com/mozilla-ai/otari/commit/adf42c21ced030ac03196f070cd34fb96f7c8bcf))
- **mcp:** Carry the MCP resolution cause on the error in [#1738](https://github.com/mozilla-ai/otari/pull/1738) by [@peteski22](https://github.com/peteski22) ([`6a8bd8d`](https://github.com/mozilla-ai/otari/commit/6a8bd8d15fa359cd441c2c4a73244478c9a5d6b7))
- **tools:** Accumulate streaming tool-loop usage across rounds in [#1789](https://github.com/mozilla-ai/otari/pull/1789) by [@AloysJehwin](https://github.com/AloysJehwin) ([`e266798`](https://github.com/mozilla-ai/otari/commit/e26679887afd1334f83d9b286b6ab5e0dc970790))
- **catalog:** Label hosted offerings hosted and BYO keys "org key" in [#1698](https://github.com/mozilla-ai/otari/pull/1698) by [@tbille](https://github.com/tbille) ([`246fee1`](https://github.com/mozilla-ai/otari/commit/246fee10c2e941ca13a4c5a625e244bd20c0ab90))


### Features

- **providers:** Deprecate calling an undeclared provider through its env var in [#1736](https://github.com/mozilla-ai/otari/pull/1736) by [@daavoo](https://github.com/daavoo) ([`23609e3`](https://github.com/mozilla-ai/otari/commit/23609e3dc28004332f7f7cd4a09ac3921b034b27))
- **pricing:** Surface unpriced usage to operators in [#1634](https://github.com/mozilla-ai/otari/pull/1634) by [@hasangzl](https://github.com/hasangzl) ([`9085b01`](https://github.com/mozilla-ai/otari/commit/9085b014d80437f149fcc5dca57d90f74edcfe17))
- **organizations:** Invite several members at once in [#1759](https://github.com/mozilla-ai/otari/pull/1759) by [@daavoo](https://github.com/daavoo) ([`30b8612`](https://github.com/mozilla-ai/otari/commit/30b86123475f1954fdb6239246bb32e6061cb72b))
- **tools:** Add an Otari-Web-Search header to run a provider search keyword on the gateway in [#1642](https://github.com/mozilla-ai/otari/pull/1642) by [@daavoo](https://github.com/daavoo) ([`f360105`](https://github.com/mozilla-ai/otari/commit/f36010557d576c979afaaa1ac6f0f732cedf7dd5))
- **dashboard:** Default a new key's expiry time to midnight in [#1791](https://github.com/mozilla-ai/otari/pull/1791) by [@tbille](https://github.com/tbille) ([`de9e119`](https://github.com/mozilla-ai/otari/commit/de9e11907383775b2f18968f3d31839e1e2e13c4))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.12.1...v0.13.0
## [0.12.1](https://github.com/mozilla-ai/otari/releases/tag/v0.12.1) - 2026-09-25



### Features

- **guardrails:** Make a gate's message optional in [#1734](https://github.com/mozilla-ai/otari/pull/1734) by [@agpituk](https://github.com/agpituk) ([`98c44a9`](https://github.com/mozilla-ai/otari/commit/98c44a95a4f1eb114d0c1f496b0b8737f3599312))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.12.0...v0.12.1
## [0.12.0](https://github.com/mozilla-ai/otari/releases/tag/v0.12.0) - 2026-09-25



### Bug Fixes

- **web:** Align activity pinned columns when no selection column renders in [#1633](https://github.com/mozilla-ai/otari/pull/1633) by [@daavoo](https://github.com/daavoo) ([`02cc6e9`](https://github.com/mozilla-ai/otari/commit/02cc6e9960c855fbad5e94b51f6d52908b32f8e8))
- **hybrid:** Name the last attempt tried on a total failure in [#1709](https://github.com/mozilla-ai/otari/pull/1709) by [@peteski22](https://github.com/peteski22) ([`2215e11`](https://github.com/mozilla-ai/otari/commit/2215e110ba74b70e201ccd54b134e0d03a2c9c0e))
- **hook:** Report every fail-open exit where the agent can see it in [#1721](https://github.com/mozilla-ai/otari/pull/1721) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`33f7cb2`](https://github.com/mozilla-ai/otari/commit/33f7cb2cc23d053a19cc495e1bda50531a80096e))
- **cli:** Make the agent-side CLI explain itself on a first run in [#1722](https://github.com/mozilla-ai/otari/pull/1722) by [@agpituk](https://github.com/agpituk) ([`7534fde`](https://github.com/mozilla-ai/otari/commit/7534fde9c6c663adc6b20f0e8f2b6f7077addcd8))
- **mcp:** Refuse an unknown server id alike in both modes in [#1706](https://github.com/mozilla-ai/otari/pull/1706) by [@peteski22](https://github.com/peteski22) ([`5e57c06`](https://github.com/mozilla-ai/otari/commit/5e57c063b60f64a564edcfe7cd7a0cd74276f3d8))
- **BREAKING:** **mcp:** Refuse a peer answer that omits the servers key in [#1716](https://github.com/mozilla-ai/otari/pull/1716) by [@peteski22](https://github.com/peteski22) ([`ec42446`](https://github.com/mozilla-ai/otari/commit/ec42446117f4ee9b184842e59e61954f7d753018))


### Features

- **BREAKING:** **policy-checks:** Say when every gate runs, and what it can see there in [#1677](https://github.com/mozilla-ai/otari/pull/1677) by [@agpituk](https://github.com/agpituk) ([`db4b73d`](https://github.com/mozilla-ai/otari/commit/db4b73da15600494d877c7d65a29ea9503c26aa9))
- **BREAKING:** **policy-checks:** Rename Agent Gates to Agent Guardrails in [#1685](https://github.com/mozilla-ai/otari/pull/1685) by [@agpituk](https://github.com/agpituk) ([`d7c771f`](https://github.com/mozilla-ai/otari/commit/d7c771f25e5f2588ed35f810f2c006de5f455024))
- **dashboard:** Link the sign-in header's logo back to the site in [#1686](https://github.com/mozilla-ai/otari/pull/1686) by [@jigjigjig](https://github.com/jigjigjig) ([`463fba5`](https://github.com/mozilla-ai/otari/commit/463fba50bcbee9683e464254859e99276b7d061b))
- **policy-checks:** Check a guardrail offline with `otari guardrails validate` in [#1693](https://github.com/mozilla-ai/otari/pull/1693) by [@agpituk](https://github.com/agpituk) ([`44c2ae4`](https://github.com/mozilla-ai/otari/commit/44c2ae40a0ec2ea4c6b0b160dd795f3a232dc23b))
- **BREAKING:** **policy-checks:** Refuse a read before the file enters the transcript in [#1696](https://github.com/mozilla-ai/otari/pull/1696) by [@agpituk](https://github.com/agpituk) ([`0c06ac4`](https://github.com/mozilla-ai/otari/commit/0c06ac414f2da9724fa20f0b45e27750a59acec6))
- **BREAKING:** **gateway:** In-product feedback is on by default on upgrade; feedback_enabled: false turns it off in [#1676](https://github.com/mozilla-ai/otari/pull/1676) by [@jigjigjig](https://github.com/jigjigjig) ([`55a9336`](https://github.com/mozilla-ai/otari/commit/55a933674e771b2995dfa6e0fba950ca0ad30e52))
- **BREAKING:** **policy-checks:** Compose a guardrail from .otari/guardrails/ in [#1704](https://github.com/mozilla-ai/otari/pull/1704) by [@agpituk](https://github.com/agpituk) ([`a9ebcb4`](https://github.com/mozilla-ai/otari/commit/a9ebcb43694285599fc1c6b647016749cb7a0b6d))
- **BREAKING:** **api:** Rename Otari's X- prefixed response headers in [#1667](https://github.com/mozilla-ai/otari/pull/1667) by [@peteski22](https://github.com/peteski22) ([`7ce2279`](https://github.com/mozilla-ai/otari/commit/7ce227924bd6bf4c21bcd36bb0bff10e807115a8))
- **policy-checks:** Deliver a judge gate's finding to the agent, not only the person in [#1719](https://github.com/mozilla-ai/otari/pull/1719) by [@agpituk](https://github.com/agpituk) ([`981353c`](https://github.com/mozilla-ai/otari/commit/981353c696d4b1e786180814df7c3af9d18a6aad))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.11.0...v0.12.0
## [0.11.0](https://github.com/mozilla-ai/otari/releases/tag/v0.11.0) - 2026-09-24



### Features

- **catalog:** Let a guest browse the hosted models and start an account from one in [#1652](https://github.com/mozilla-ai/otari/pull/1652) by [@jigjigjig](https://github.com/jigjigjig) ([`538f247`](https://github.com/mozilla-ai/otari/commit/538f24790d0fc787185ccbe24042e33749dbcae2))
- **dashboard:** Send feedback to the Otari team from the top bar in [#1655](https://github.com/mozilla-ai/otari/pull/1655) by [@jigjigjig](https://github.com/jigjigjig) ([`558209f`](https://github.com/mozilla-ai/otari/commit/558209ffe604b98f642ddd9f7e193f80b7dee55b))
- **dashboard:** Seams for a dashboard that reaches several deployments in [#1669](https://github.com/mozilla-ai/otari/pull/1669) by [@tbille](https://github.com/tbille) ([`cf5e1fa`](https://github.com/mozilla-ai/otari/commit/cf5e1fab56446f966f73c3c7fc4dea206773954a))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.10.0...v0.11.0
## [0.10.0](https://github.com/mozilla-ai/otari/releases/tag/v0.10.0) - 2026-09-24



### Bug Fixes

- **messages:** Let container auto through the managed-credential gate in [#1618](https://github.com/mozilla-ai/otari/pull/1618) by [@hasangzl](https://github.com/hasangzl) ([`f9748a8`](https://github.com/mozilla-ai/otari/commit/f9748a8819e3fa9e2ea00b378beed5e17db1d9ad))
- **dashboard:** Seat the account band on the bottom edge of the rail in [#1641](https://github.com/mozilla-ai/otari/pull/1641) by [@jigjigjig](https://github.com/jigjigjig) ([`1cddb70`](https://github.com/mozilla-ai/otari/commit/1cddb707f3415ff727dfd2a8769d2d043a29f57c))


### Features

- **policy-checks:** Support Codex as a hook harness alongside Claude Code in [#1447](https://github.com/mozilla-ai/otari/pull/1447) by [@agpituk](https://github.com/agpituk) ([`178810f`](https://github.com/mozilla-ai/otari/commit/178810fd2d3b605f8cafcce9ad32e653f43eaeb5))
- **policy-checks:** Evaluate otari hook policies locally by default in [#1448](https://github.com/mozilla-ai/otari/pull/1448) by [@agpituk](https://github.com/agpituk) ([`377fc9e`](https://github.com/mozilla-ai/otari/commit/377fc9eb482d40bb1f49d5e61d43271611309774))
- **policy-checks:** Add otari gates generate and run hook gates concurrently in [#1542](https://github.com/mozilla-ai/otari/pull/1542) by [@agpituk](https://github.com/agpituk) ([`4e404b7`](https://github.com/mozilla-ai/otari/commit/4e404b7209af730cdc9b19c4f95e44a99ee56082))
- **guardrails:** Add an endpoint to test a mandate on its own guardrails service by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`5137351`](https://github.com/mozilla-ai/otari/commit/5137351857a1463778d3eb5712bbdd0e0ba0eb80))
- **dashboard:** Add a test action to mandates on your own guardrails service by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`bde5bf1`](https://github.com/mozilla-ai/otari/commit/bde5bf143a3750759ae8acf62fb2a4c312822369))
- **cli:** Ship the agent-side otari CLI as the otari-agent package in [#1581](https://github.com/mozilla-ai/otari/pull/1581) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`509314e`](https://github.com/mozilla-ai/otari/commit/509314e4e4f571da4d0f0388f178e6da1bceb20d))
- **cli:** Render the homebrew formula from the lock by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2445c09`](https://github.com/mozilla-ai/otari/commit/2445c09dad198e4846bb855eb7b92602c9b49580))
- **dashboard:** Show each MCP server's id with a copy button in [#1624](https://github.com/mozilla-ai/otari/pull/1624) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`f5f0d9c`](https://github.com/mozilla-ai/otari/commit/f5f0d9cb492dbb1f234c06ac45f84d98ef9167d1))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.9.0...v0.10.0
## [0.9.0](https://github.com/mozilla-ai/otari/releases/tag/v0.9.0) - 2026-09-23



### Bug Fixes

- **budgets:** Stop a spend ceiling outliving a concurrently deleted workspace in [#1538](https://github.com/mozilla-ai/otari/pull/1538) by [@peteski22](https://github.com/peteski22) ([`dc45c0e`](https://github.com/mozilla-ai/otari/commit/dc45c0e7f37c937cb9095eabdf134663119490d8))
- **tools:** Read the code executor the same way on every input in [#1539](https://github.com/mozilla-ai/otari/pull/1539) by [@peteski22](https://github.com/peteski22) ([`9fc35f4`](https://github.com/mozilla-ai/otari/commit/9fc35f43ced667b889fd07ce4ffa2673c5022aa7))
- **guardrails:** List only the guardrails a stored row can build by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`a7a90c9`](https://github.com/mozilla-ai/otari/commit/a7a90c93c9ad11ebf0b1cb13fe7fab00fcf56012))
- **guardrails:** Regenerate the dashboard client for the validate_kwargs text in [#1495](https://github.com/mozilla-ai/otari/pull/1495) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`de02ea3`](https://github.com/mozilla-ai/otari/commit/de02ea3a9fdd42605bbd6a07774abe2404d51391))
- **guardrails:** Retry a guardrail build that ran out of time by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`181f8a8`](https://github.com/mozilla-ai/otari/commit/181f8a818961993c1832d2d3b850c72c853f8ac8))
- **dashboard:** Stop discard from submitting the form it discards in [#1546](https://github.com/mozilla-ai/otari/pull/1546) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`f574590`](https://github.com/mozilla-ai/otari/commit/f5745904d1abf5ae21184fce0eea18f901cadfee))
- **catalog:** Withhold a hosted model the deployment no longer advertises in [#1564](https://github.com/mozilla-ai/otari/pull/1564) by [@tbille](https://github.com/tbille) ([`3919387`](https://github.com/mozilla-ai/otari/commit/39193878d5cdfc63f608b367784e2d000091e476))


### Features

- **guardrails:** Store an organization's own guardrail definition by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`fc397c1`](https://github.com/mozilla-ai/otari/commit/fc397c1ea4043c80af3479cd5b5ca9ac293fff7a))
- **invitations:** Hand admins a shareable accept link and let invitees set a password on accept in [#1562](https://github.com/mozilla-ai/otari/pull/1562) by [@tbille](https://github.com/tbille) ([`d19dd96`](https://github.com/mozilla-ai/otari/commit/d19dd9676b0a1f1c6ccfae6f1eb148f1e7dae0de))
- **guardrails:** Look up one built-in guardrail by name in [#1459](https://github.com/mozilla-ai/otari/pull/1459) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`336f9e4`](https://github.com/mozilla-ai/otari/commit/336f9e4e466eb52fb389be9d30af1dbb8baff87b))
- **guardrails:** Deny any_llm to an organization's own store by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`8d355b2`](https://github.com/mozilla-ai/otari/commit/8d355b21909eb2c03d0e15d17df1eed321d80ed8))
- **guardrails:** Write an organization's own guardrail definition by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`821e84e`](https://github.com/mozilla-ai/otari/commit/821e84e78b55666d3e58f772cac03568e3a636cc))
- **api:** Serve an organization's guardrail definitions by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`1389549`](https://github.com/mozilla-ai/otari/commit/13895498fe5dcfb2f10dc21c36b93a1a830edee1))
- **guardrails:** Refuse dropping a definition a mandate names by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`425ab36`](https://github.com/mozilla-ai/otari/commit/425ab3694a43acd1a1136ac17ef6eb9f18e4b592))
- **guardrails:** Let an organization mandate a guardrail it defined by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2e64713`](https://github.com/mozilla-ai/otari/commit/2e6471378367c898c00d7a87bdecad2d13064966))
- **guardrails:** Check a definition's stored endpoint before it is saved by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`3bdb608`](https://github.com/mozilla-ai/otari/commit/3bdb6087b96d936c1899372f700c0ead5248c8e6))
- **guardrails:** Read every enabled definition in one query by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`0fb9f7d`](https://github.com/mozilla-ai/otari/commit/0fb9f7dc149b164b6b565e90795e3c6152170781))
- **guardrails:** Build an organization's definitions and hold them ready by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`5bdeacd`](https://github.com/mozilla-ai/otari/commit/5bdeacd3fa07f77492d5e78e62d29df3a5038cae))
- **gateway:** Prime the guardrail runner at boot and keep it current by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`d83eee6`](https://github.com/mozilla-ai/otari/commit/d83eee681a93a4ccb862f8d9e8936de8921abad7))
- **guardrails:** Carry a mandate's definition id to the request path by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`bef8cb7`](https://github.com/mozilla-ai/otari/commit/bef8cb761ff8cfd85a2b73d2fcc752d751bb342e))
- **guardrails:** Keep the definition that serves a profile through the merge by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`eb3b0b9`](https://github.com/mozilla-ai/otari/commit/eb3b0b9e4cbfe891a3ba509acf30df8dc0d154dd))
- **guardrails:** Answer a check with the guardrail this worker holds by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`dbeb131`](https://github.com/mozilla-ai/otari/commit/dbeb131814918b26b6c4aa17ad48130c91765814))
- **gateway:** Run a mandated definition on the request path by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`4d8898d`](https://github.com/mozilla-ai/otari/commit/4d8898d282a6b59b506aa12e1de32d61cc315b7d))
- **guardrails:** Answer which version of a definition this worker holds by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`a0428ec`](https://github.com/mozilla-ai/otari/commit/a0428ec0dc0d99b9aca399fdfcf74de547f8c578))
- **api:** Report whether a guardrail definition is actually running by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`8d0ac86`](https://github.com/mozilla-ai/otari/commit/8d0ac868609d148d6a2fd326d4b2c277ef47bb59))
- **api:** Rebuild a guardrail definition when it is written by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`0a2d924`](https://github.com/mozilla-ai/otari/commit/0a2d9249b19aac5d1b7cb771c395c0665d5bf250))
- **config:** Size the guardrail thread pool from the deployment by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`60bc87f`](https://github.com/mozilla-ai/otari/commit/60bc87f6b7c64fb3f291f0ad2419f50188f9254a))
- **api:** Publish the organization guardrails surface by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`37a2bc2`](https://github.com/mozilla-ai/otari/commit/37a2bc276fe108d59ba5dc9656b7ff6a9c91d356))
- **dashboard:** Add hooks for the built-in guardrail catalog and definitions by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`0695b07`](https://github.com/mozilla-ai/otari/commit/0695b075f3e617524cd680491b36db6522a4d23f))
- **dashboard:** Read the checks and fields a built-in guardrail offers in [#1545](https://github.com/mozilla-ai/otari/pull/1545) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`11494e3`](https://github.com/mozilla-ai/otari/commit/11494e360d0c46c277cc339eb75f8a8532ef9ad7))
- **dashboard:** Keep a guardrail definition's secrets across an edit by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`f5f1e3c`](https://github.com/mozilla-ai/otari/commit/f5f1e3c3783e126d0ad543359c19dec1f9a1d876))
- **dashboard:** Add the dialog that sets up a guardrail otari runs itself by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`3b5bf44`](https://github.com/mozilla-ai/otari/commit/3b5bf448b5350f83f1169fb864b7b61aa01d028e))
- **dashboard:** Add the dialog that says where a guardrail runs by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`2a86206`](https://github.com/mozilla-ai/otari/commit/2a86206b2d28c721b240d6cf8f9f2bdafb68afed))
- **dashboard:** Open the two guardrail dialogs from the organization card by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`f6b59b5`](https://github.com/mozilla-ai/otari/commit/f6b59b521ed93e0cc92a2a6a7657018e299bd3cd))
- **dashboard:** Ask for a guardrail's JSON arguments as checkboxes by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`22200c0`](https://github.com/mozilla-ai/otari/commit/22200c0c133ae2df42c672374da5bf06b8447185))
- **dashboard:** Call the definition action configure guardrail by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`825f043`](https://github.com/mozilla-ai/otari/commit/825f043cd33cde4ee7fab0f4e98beca7abaa33e6))
- **dashboard:** Say when an organization guardrail is not running by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`33bbbd2`](https://github.com/mozilla-ai/otari/commit/33bbbd29a14933921ec7ba4baf00c2e0c4888969))
- **dashboard:** Mark the card's mandates whose guardrail is not running in [#1547](https://github.com/mozilla-ai/otari/pull/1547) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`a23303e`](https://github.com/mozilla-ai/otari/commit/a23303e30662bcd354855b0656bb7fbd647bcc51))
- **dashboard:** Add the organization guardrails page by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`fba88fc`](https://github.com/mozilla-ai/otari/commit/fba88fc94985c21a65c43810f0e79519972ce3c2))
- **dashboard:** Say configure guardrail on the organization page in [#1548](https://github.com/mozilla-ai/otari/pull/1548) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`be6f82d`](https://github.com/mozilla-ai/otari/commit/be6f82db59c1ba74329f01ce3ee62b60c5494cfa))
- **guardrails:** Test an organization's guardrail definition by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`cc5d552`](https://github.com/mozilla-ai/otari/commit/cc5d552f6eb332c09ae0a08a2a776fc4b016cb41))
- **dashboard:** Test a configured guardrail from its row in [#1550](https://github.com/mozilla-ai/otari/pull/1550) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`233bada`](https://github.com/mozilla-ai/otari/commit/233bada3464d2081494fdc9da28de4d492a11aa0))
- **dashboard:** Show a workspace the guardrails that apply to it in [#1551](https://github.com/mozilla-ai/otari/pull/1551) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`bb18e93`](https://github.com/mozilla-ai/otari/commit/bb18e930bfa747428cb95b12a266ef3900086d31))
- Return request id and inline cost on standalone responses by [@daavoo](https://github.com/daavoo) ([`07f97db`](https://github.com/mozilla-ai/otari/commit/07f97dbed145757adb43809fd22808d7441a9d0c))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.8.0...v0.9.0
## [0.8.0](https://github.com/mozilla-ai/otari/releases/tag/v0.8.0) - 2026-09-22



### Features

- **BREAKING:** **catalog:** Reach a model by vendor/model and pin a provider with provider:vendor/model in [#1521](https://github.com/mozilla-ai/otari/pull/1521) by [@tbille](https://github.com/tbille) ([`fc99acc`](https://github.com/mozilla-ai/otari/commit/fc99acc34bc37adcf7f34f24dc765ffa9940caae))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.7.0...v0.8.0
## [0.7.0](https://github.com/mozilla-ai/otari/releases/tag/v0.7.0) - 2026-09-22



### Bug Fixes

- **tools:** Drop the X- prefix from the code-execution header in [#1496](https://github.com/mozilla-ai/otari/pull/1496) by [@peteski22](https://github.com/peteski22) ([`cc5c5ed`](https://github.com/mozilla-ai/otari/commit/cc5c5ed624add1c92e141255bd81a25e0e6d2f7d))
- Name this project's install command when an optional extra is missing in [#1515](https://github.com/mozilla-ai/otari/pull/1515) by [@peteski22](https://github.com/peteski22) ([`cc617f3`](https://github.com/mozilla-ai/otari/commit/cc617f3f699f1a1d08e108ef674d9161ba61030a))


### Features

- **catalog:** Search the model catalog and the roster on the server in [#1436](https://github.com/mozilla-ai/otari/pull/1436) by [@khaledosman](https://github.com/khaledosman) ([`cf2968c`](https://github.com/mozilla-ai/otari/commit/cf2968c16563a18a484790e1665cc0219e134e1a))
- **dashboard:** Show providers and model makers with their own marks in [#1427](https://github.com/mozilla-ai/otari/pull/1427) by [@jigjigjig](https://github.com/jigjigjig) ([`4a1015c`](https://github.com/mozilla-ai/otari/commit/4a1015c0c3f3419fcab57c5803e527c67ea37ab1))
- **tenancy:** Answer the members page from one roster row in [#1437](https://github.com/mozilla-ai/otari/pull/1437) by [@khaledosman](https://github.com/khaledosman) ([`b8befec`](https://github.com/mozilla-ai/otari/commit/b8befecb5d99bd46e66427c03fcf5ab3e0181e26))
- **policy-checks:** Let a repo author its own check_passed verifier ([`adaa323`](https://github.com/mozilla-ai/otari/commit/adaa32332f8f33e5a6cf177418ca249b469f7122))
- **policy-checks:** Add a second check_passed verifier, no-stranded-docblocks ([`0021347`](https://github.com/mozilla-ai/otari/commit/0021347048004b48e601d55b1814088790c2e921))
- **tools:** Add the code-execution vocabulary and its settings by [@daavoo](https://github.com/daavoo) ([`1fe96a6`](https://github.com/mozilla-ai/otari/commit/1fe96a6c833031c84df437a9b219b35842d3b2d1))
- **files:** Add the fsspec store and the shared file helpers by [@daavoo](https://github.com/daavoo) ([`a1a2013`](https://github.com/mozilla-ai/otari/commit/a1a20135480d7f261ffd85ed50581678c9e62c64))
- **files:** Serve both SDKs' Files APIs, with the schema and services behind them by [@daavoo](https://github.com/daavoo) ([`d0ca835`](https://github.com/mozilla-ai/otari/commit/d0ca83548b7a5122d3c2dff3c78a677dbfffd9a0))
- **tools:** Run provider-native code execution on the sandbox when the model has none by [@daavoo](https://github.com/daavoo) ([`ff9dfd8`](https://github.com/mozilla-ai/otari/commit/ff9dfd8618d68cb76b3b328172fad502684e97f2))
- **providers:** Offer, price and switch an organization's models on its own keys in [#1456](https://github.com/mozilla-ai/otari/pull/1456) by [@tbille](https://github.com/tbille) ([`1891972`](https://github.com/mozilla-ai/otari/commit/189197204d652f7fa7ceec1985b99755dcaabf9c))
- **files:** Serve Anthropic's GA Files API shape and refuse the files beta header in [#1509](https://github.com/mozilla-ai/otari/pull/1509) by [@peteski22](https://github.com/peteski22) ([`05c7192`](https://github.com/mozilla-ai/otari/commit/05c7192d0128f3ecb33be7b935cce13294c8f9d1))
- **sandbox:** Run code on a hosted provider, through a port rather than a second service by [@daavoo](https://github.com/daavoo) ([`d9cdc26`](https://github.com/mozilla-ai/otari/commit/d9cdc2638ce3298b2f437c451346f1ff85de63ee))
- **sandbox:** Resume a code-execution sandbox across requests by container id in [#1433](https://github.com/mozilla-ai/otari/pull/1433) by [@daavoo](https://github.com/daavoo) ([`5b5c7f9`](https://github.com/mozilla-ai/otari/commit/5b5c7f90410c7cd2ac90e1f1e69f046a15ba75f3))
- **compose:** Add SeaweedFS as a self-hosted object store, and test the fsspec file store against it in [#1514](https://github.com/mozilla-ai/otari/pull/1514) by [@peteski22](https://github.com/peteski22) ([`423624e`](https://github.com/mozilla-ai/otari/commit/423624e1172affba3356509ffe5fe0a61d934be6))
- **files:** Copy the files a provider's code produces into Otari's store in [#1517](https://github.com/mozilla-ai/otari/pull/1517) by [@peteski22](https://github.com/peteski22) ([`ef31842`](https://github.com/mozilla-ai/otari/commit/ef318425dfbf3dda39f024d4247aaee54803b219))


### Maintenance

- **BREAKING:** **tools:** The code executor defaults to auto on upgrade; code_execution_executor: provider keeps forwarding in [#1507](https://github.com/mozilla-ai/otari/pull/1507) by [@peteski22](https://github.com/peteski22) ([`6264380`](https://github.com/mozilla-ai/otari/commit/6264380e06f3f05c96be9e683351bce28907257e))
- **BREAKING:** **files:** GET /api/v1/files pages and the sweep reclaims files on upgrade; files_sweep_interval_sec: 0 disables the sweep in [#1508](https://github.com/mozilla-ai/otari/pull/1508) by [@peteski22](https://github.com/peteski22) ([`e424d08`](https://github.com/mozilla-ai/otari/commit/e424d081ee975fad14e0ce08bcde0a4ce8eb1792))


### Other

- Fixed wrong API URL in docker-compose.yml in [#1435](https://github.com/mozilla-ai/otari/pull/1435) by [@aittalam](https://github.com/aittalam) ([`ae17044`](https://github.com/mozilla-ai/otari/commit/ae170442b360e30311aabaed176b732231807c46))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.6.5...v0.7.0
## [0.6.5](https://github.com/mozilla-ai/otari/releases/tag/v0.6.5) - 2026-09-21



### Bug Fixes

- **dashboard:** Keep an unsaved settings edit when the server value moves in [#1390](https://github.com/mozilla-ai/otari/pull/1390) by [@khaledosman](https://github.com/khaledosman) ([`b49638d`](https://github.com/mozilla-ai/otari/commit/b49638d39f21eeeb93d250ee8deddfc1c852137e))
- **dashboard:** Read the query cache as the external store it is in [#1397](https://github.com/mozilla-ai/otari/pull/1397) by [@khaledosman](https://github.com/khaledosman) ([`57f245c`](https://github.com/mozilla-ai/otari/commit/57f245ca6291fd5025de7fb39f834eb994b58ae5))
- **tenancy:** Stop a workspace delete leaving a joining member's ceiling behind in [#1395](https://github.com/mozilla-ai/otari/pull/1395) by [@peteski22](https://github.com/peteski22) ([`b330b37`](https://github.com/mozilla-ai/otari/commit/b330b379cf912782c46cafba86d480483e8ec71f))
- **dashboard:** Remove API key table copy action in [#1361](https://github.com/mozilla-ai/otari/pull/1361) by [@jigjigjig](https://github.com/jigjigjig) ([`610a6a5`](https://github.com/mozilla-ai/otari/commit/610a6a5ca6728b62a294b2b0c6d287ffc8e63bd8))
- **dashboard:** Move Providers into organization General settings in [#1305](https://github.com/mozilla-ai/otari/pull/1305) by [@jigjigjig](https://github.com/jigjigjig) ([`472de4b`](https://github.com/mozilla-ai/otari/commit/472de4b5b328434083c31a9e9a3610d06ab591fe))
- **dashboard:** Offer the Playground the models the catalog lists in [#1418](https://github.com/mozilla-ai/otari/pull/1418) by [@tbille](https://github.com/tbille) ([`13419be`](https://github.com/mozilla-ai/otari/commit/13419beb115a76ab24c1e57094f5c5f5c8b5b68b))
- **dashboard:** Page the organization rate overrides table in [#1424](https://github.com/mozilla-ai/otari/pull/1424) by [@khaledosman](https://github.com/khaledosman) ([`f919407`](https://github.com/mozilla-ai/otari/commit/f919407d33b4a6ac9bd30cb8048a9ebcd6a69be6))
- **usage:** Redact the upstream error before it is stored on the usage row in [#1426](https://github.com/mozilla-ai/otari/pull/1426) by [@daavoo](https://github.com/daavoo) ([`9e7531c`](https://github.com/mozilla-ai/otari/commit/9e7531c7f1b7675b736af3d79dae76047551ed92))
- **policy-checks:** Keep the judge gate bounded, out of its own hooks, and within the server's own budget ([`466774d`](https://github.com/mozilla-ai/otari/commit/466774d4fd52984d92f0917d2d096173cd989f48))
- **policy-checks:** Fail open only on truly unfixable judge evidence, never on a fixable gap ([`ac2a9ae`](https://github.com/mozilla-ai/otari/commit/ac2a9ae8731eb0a77ebae3c91e3b93237ec1cd2e))
- **policy-checks:** Guard the gates-file read so it fails open on non-UTF-8 or a race in [#1387](https://github.com/mozilla-ai/otari/pull/1387) ([`03c979a`](https://github.com/mozilla-ai/otari/commit/03c979ad5d717d646e2164eade4007db7a3951a9))
- **dashboard:** Page the organization spend ceilings table in [#1429](https://github.com/mozilla-ai/otari/pull/1429) by [@khaledosman](https://github.com/khaledosman) ([`e1561f2`](https://github.com/mozilla-ai/otari/commit/e1561f2bb13c9c280942d1134eeb00ec778ff62f))
- **hybrid:** Accept the standalone credential headers on the platform path in [#1423](https://github.com/mozilla-ai/otari/pull/1423) by [@tbille](https://github.com/tbille) ([`d1916bb`](https://github.com/mozilla-ai/otari/commit/d1916bb17453476e4332609c43b7fe6b324c3db3))


### Features

- **pricing:** Answer current model rates on their own paged route in [#1419](https://github.com/mozilla-ai/otari/pull/1419) by [@khaledosman](https://github.com/khaledosman) ([`2689f60`](https://github.com/mozilla-ai/otari/commit/2689f60a84880a5de015f1756bfb115498525a29))
- **overview:** Summarize the dashboard overview server-side in [#1428](https://github.com/mozilla-ai/otari/pull/1428) by [@khaledosman](https://github.com/khaledosman) ([`6513128`](https://github.com/mozilla-ai/otari/commit/65131288a2f4307481ecf2cd0154416b5b245794))
- **policy-checks:** Add a judge gate that evaluates a rubric via a local model call ([`011ed0b`](https://github.com/mozilla-ai/otari/commit/011ed0b137b93047703faa6404b1b11225d486a3))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.6.4...v0.6.5
## [0.6.4](https://github.com/mozilla-ai/otari/releases/tag/v0.6.4) - 2026-09-18



### Bug Fixes

- Preserve retryable sandbox availability errors in [#1233](https://github.com/mozilla-ai/otari/pull/1233) by [@hasangzl](https://github.com/hasangzl) ([`25ad399`](https://github.com/mozilla-ai/otari/commit/25ad3998ed1045c9ce1087f8200bd7c01f69a8e2))
- **release:** Mark breaking changes in the release notes in [#1317](https://github.com/mozilla-ai/otari/pull/1317) by [@peteski22](https://github.com/peteski22) ([`3b9a8a7`](https://github.com/mozilla-ai/otari/commit/3b9a8a7984207cc34a2aa4be27f5d6ce86c340f3))
- **dashboard:** Offer a fresh verification link on the unverified sign-in refusal in [#1324](https://github.com/mozilla-ai/otari/pull/1324) by [@tbille](https://github.com/tbille) ([`c02933b`](https://github.com/mozilla-ai/otari/commit/c02933b7d71d0ff5bb26c9b1425bcb0cbe261421))
- **clipboard:** Restore cleanup when legacyCopy's select() throws in [#1186](https://github.com/mozilla-ai/otari/pull/1186) by [@AmirF194](https://github.com/AmirF194) ([`c2bd608`](https://github.com/mozilla-ai/otari/commit/c2bd608b5dc8c5e98227a7954fff63befe2f4bed))
- **dashboard:** Preserve add-provider dialog state across tab switches in [#1105](https://github.com/mozilla-ai/otari/pull/1105) by [@AloysJehwin](https://github.com/AloysJehwin) ([`854d9d7`](https://github.com/mozilla-ai/otari/commit/854d9d7cc3672aa126c5077002967654d59aa26a))
- **dashboard:** Keep an API base typed before the provider's hints land in [#1333](https://github.com/mozilla-ai/otari/pull/1333) by [@khaledosman](https://github.com/khaledosman) ([`2215cc4`](https://github.com/mozilla-ai/otari/commit/2215cc48584a2c5f87d3cfaf906068c0aaeaf43a))
- **dashboard:** Let the pricing review and share frames be dismissed in [#936](https://github.com/mozilla-ai/otari/pull/936) by [@mikemikimike](https://github.com/mikemikimike) ([`8d80407`](https://github.com/mozilla-ai/otari/commit/8d80407541db9448793b51ab92c4e9bcf492767a))
- **gateway:** Forward ttft_ms in hybrid-mode usage reports in [#1210](https://github.com/mozilla-ai/otari/pull/1210) by [@AmirF194](https://github.com/AmirF194) ([`0e3a38b`](https://github.com/mozilla-ai/otari/commit/0e3a38b37036ca9f6433781593990e1bb18c17f3))
- **dashboard:** Render every number and cost in one locale in [#1365](https://github.com/mozilla-ai/otari/pull/1365) by [@khaledosman](https://github.com/khaledosman) ([`62cbde3`](https://github.com/mozilla-ai/otari/commit/62cbde303949b362fb55ee414809d640b78f77c7))
- **dashboard:** Raise six icon-only buttons to the 44px touch floor in [#1369](https://github.com/mozilla-ai/otari/pull/1369) by [@khaledosman](https://github.com/khaledosman) ([`7ae245e`](https://github.com/mozilla-ai/otari/commit/7ae245e973540443aa7391fe9a01f7182916bcef))
- **dashboard:** Stop measuring layout mid-drag and leaving timers running in [#1370](https://github.com/mozilla-ai/otari/pull/1370) by [@khaledosman](https://github.com/khaledosman) ([`924a19f`](https://github.com/mozilla-ai/otari/commit/924a19fa390fc4371e12fcdc6939a1cb5bb8351b))
- **dashboard:** Use rem for confirmed arbitrary widths in [#1367](https://github.com/mozilla-ai/otari/pull/1367) by [@LejeuneA](https://github.com/LejeuneA) ([`152e189`](https://github.com/mozilla-ai/otari/commit/152e189128169c42c0c16c6a8249effda3a6dd09))
- **dashboard:** Let the reader's own font size decide the root in [#1372](https://github.com/mozilla-ai/otari/pull/1372) by [@khaledosman](https://github.com/khaledosman) ([`80dba5c`](https://github.com/mozilla-ai/otari/commit/80dba5c4f2d03067bf58c172e38ee26689f849c3))


### Features

- **web-fetch:** Part 3 activate managed Fetch in [#979](https://github.com/mozilla-ai/otari/pull/979) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`22f8d54`](https://github.com/mozilla-ai/otari/commit/22f8d543190e06e25a62e50afd08c2b9d2cf4cde))
- **welcome:** Redesign the welcome page in the dashboard's divided-surface language in [#1104](https://github.com/mozilla-ai/otari/pull/1104) by [@jigjigjig](https://github.com/jigjigjig) ([`cda3c41`](https://github.com/mozilla-ai/otari/commit/cda3c4174fcfd36919631ebc2ca2be64082bf697))
- **web-fetch:** Part 4 add dashboard operator surfaces in [#1017](https://github.com/mozilla-ai/otari/pull/1017) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`19f895e`](https://github.com/mozilla-ai/otari/commit/19f895eb5c63ec7061d81389b96a4fdcf030e772))
- **keys:** Put the API key format behind a port in [#1375](https://github.com/mozilla-ai/otari/pull/1375) by [@tbille](https://github.com/tbille) ([`b3f5f5f`](https://github.com/mozilla-ai/otari/commit/b3f5f5f5cd19d276c5b3be3ade6f9133f4305047))



### New Contributors

- [@LejeuneA](https://github.com/LejeuneA) made their first contribution in [#1367](https://github.com/mozilla-ai/otari/pull/1367)
- [@hasangzl](https://github.com/hasangzl) made their first contribution in [#1233](https://github.com/mozilla-ai/otari/pull/1233)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.6.3...v0.6.4
## [0.6.3](https://github.com/mozilla-ai/otari/releases/tag/v0.6.3) - 2026-09-17



### Bug Fixes

- **dashboard:** Cap the whole organization with its own id, not the word in [#1263](https://github.com/mozilla-ai/otari/pull/1263) by [@khaledosman](https://github.com/khaledosman) ([`89cd358`](https://github.com/mozilla-ai/otari/commit/89cd35808882d03ecec58c7310db02c455ca0ccd))
- **policy-checks:** Cleanup fixes for 1229  - hooks in [#1257](https://github.com/mozilla-ai/otari/pull/1257) by [@agpituk](https://github.com/agpituk) ([`54ff172`](https://github.com/mozilla-ai/otari/commit/54ff1723201959530998e01c8e0542af1cee2b22))
- **catalog:** List hosted providers for members and flag their models as deployment-supplied in [#1261](https://github.com/mozilla-ai/otari/pull/1261) by [@tbille](https://github.com/tbille) ([`907cd93`](https://github.com/mozilla-ai/otari/commit/907cd93e784248d761952c43c990116ce7081971))
- **playground:** Index the dispatch lookup and mend an unreadable key in [#1297](https://github.com/mozilla-ai/otari/pull/1297) by [@khaledosman](https://github.com/khaledosman) ([`3193937`](https://github.com/mozilla-ai/otari/commit/31939379ee9f9b166c49de6640d38961b0d0632e))
- **dashboard:** Stop a switch of organization asking for the role it left in [#1302](https://github.com/mozilla-ai/otari/pull/1302) by [@khaledosman](https://github.com/khaledosman) ([`df70175`](https://github.com/mozilla-ai/otari/commit/df701759fa86446dcdead704b581a922e9f851ef))
- **dashboard:** Let the user guide use the whole page in [#1301](https://github.com/mozilla-ai/otari/pull/1301) by [@khaledosman](https://github.com/khaledosman) ([`af7cd7a`](https://github.com/mozilla-ai/otari/commit/af7cd7ac5bca653dea071be5b3e733c533c2d577))
- **migrations:** Keep autogenerate from dropping tables another chain owns in [#1293](https://github.com/mozilla-ai/otari/pull/1293) by [@peteski22](https://github.com/peteski22) ([`3818ce7`](https://github.com/mozilla-ai/otari/commit/3818ce7119929a4692d4d75283d1403cc362bc70))
- **policy-checks:** Submit no command evidence when aggregate bounds are exceeded by [@agpituk](https://github.com/agpituk) ([`d358f9f`](https://github.com/mozilla-ai/otari/commit/d358f9fd9536cc165dc96369d015e3832422715c))
- **policy-checks:** Scope command evidence, so a Stop gate cannot dead-end a session by [@daavoo](https://github.com/daavoo) ([`3d52624`](https://github.com/mozilla-ai/otari/commit/3d526240db4c288dcb31b522782af833b61d0d7c))
- **policy-checks:** Regenerate the dashboard client for the command_scope field in [#1278](https://github.com/mozilla-ai/otari/pull/1278) by [@daavoo](https://github.com/daavoo) ([`2fd3eb7`](https://github.com/mozilla-ai/otari/commit/2fd3eb7584ed9ef417cb2587add834f1e7d33ce4))


### Features

- **policy-checks:** Add otari hook setup, so registering the hook is not a manual JSON edit in [#1239](https://github.com/mozilla-ai/otari/pull/1239) by [@agpituk](https://github.com/agpituk) ([`f15d488`](https://github.com/mozilla-ai/otari/commit/f15d488f0a744fa9f284c87edfe114d820d11e83))
- **playground:** Serve the Playground on a hosted control plane in [#1284](https://github.com/mozilla-ai/otari/pull/1284) by [@khaledosman](https://github.com/khaledosman) ([`73ac9d9`](https://github.com/mozilla-ai/otari/commit/73ac9d95a8b8693567355d15776b9dcc903628be))
- **policy-checks:** Add command_if_changed, a gate correlating a changed path with a required command by [@agpituk](https://github.com/agpituk) ([`04582bc`](https://github.com/mozilla-ai/otari/commit/04582bca47c50b23af555901b40529ee3ac9d3a7))



### New Contributors

- [@otari-bot[bot]](https://github.com/otari-bot[bot]) made their first contribution in [#1314](https://github.com/mozilla-ai/otari/pull/1314)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.6.2...v0.6.3
## [0.6.2](https://github.com/mozilla-ai/otari/releases/tag/v0.6.2) - 2026-09-16



### Bug Fixes

- **dashboard:** Poll the build id at the path the gateway serves it on in [#1140](https://github.com/mozilla-ai/otari/pull/1140) by [@khaledosman](https://github.com/khaledosman) ([`0b4fed9`](https://github.com/mozilla-ai/otari/commit/0b4fed9a2c42094e7390acfea98cd5c5d33f4cfc))
- **dashboard:** Let an OAuth or passkey sign-in set a first password in [#1214](https://github.com/mozilla-ai/otari/pull/1214) by [@khaledosman](https://github.com/khaledosman) ([`c90f287`](https://github.com/mozilla-ai/otari/commit/c90f287ab4ff35a47652870bf9f93fa01f348852))
- **provider-keys:** Report a credential the deployment cannot decrypt in [#1217](https://github.com/mozilla-ai/otari/pull/1217) by [@khaledosman](https://github.com/khaledosman) ([`8b5bd81`](https://github.com/mozilla-ai/otari/commit/8b5bd819f2be03a27e74ba2d0b05b341f404e39f))
- **dashboard:** Show the API key fingerprint in the activation guide in [#1166](https://github.com/mozilla-ai/otari/pull/1166) by [@jigjigjig](https://github.com/jigjigjig) ([`c2d7e2e`](https://github.com/mozilla-ai/otari/commit/c2d7e2ec78c1f93f5aeea65e775caf30a0492012))
- **dashboard:** Polish model catalog navigation and remember its view in [#1219](https://github.com/mozilla-ai/otari/pull/1219) by [@jigjigjig](https://github.com/jigjigjig) ([`b156aee`](https://github.com/mozilla-ai/otari/commit/b156aeeaa0153f6dbaae25325cd56bef9ba0681d))
- **dashboard:** Polish activation modal and simplify dismissal in [#1216](https://github.com/mozilla-ai/otari/pull/1216) by [@jigjigjig](https://github.com/jigjigjig) ([`df1240b`](https://github.com/mozilla-ai/otari/commit/df1240b5e669daf031a6a3925c7da6fab69a0f00))
- **dashboard:** Center auth forms and simplify secondary actions in [#1220](https://github.com/mozilla-ai/otari/pull/1220) by [@jigjigjig](https://github.com/jigjigjig) ([`326507d`](https://github.com/mozilla-ai/otari/commit/326507d21712b469faa436dce79ab80a465652e5))
- **playground:** Improve design of playground in [#1170](https://github.com/mozilla-ai/otari/pull/1170) by [@jigjigjig](https://github.com/jigjigjig) ([`217b6fa`](https://github.com/mozilla-ai/otari/commit/217b6fa2c72080ed421f670ec94bd555f1dbe0b0))
- **dashboard:** Restore auth popover and catalog CI in [#1232](https://github.com/mozilla-ai/otari/pull/1232) by [@jigjigjig](https://github.com/jigjigjig) ([`8a2ac08`](https://github.com/mozilla-ai/otari/commit/8a2ac08fff17fb51f81e1ebb57a420a843c7069a))
- **web:** Clarify API key actions and responsive layouts in [#1225](https://github.com/mozilla-ai/otari/pull/1225) by [@jigjigjig](https://github.com/jigjigjig) ([`df80e69`](https://github.com/mozilla-ai/otari/commit/df80e693cbb1bd0c4d73c396d0e50713bb941eca))
- **db:** Close the request session when a data-plane dependency is torn down in [#1237](https://github.com/mozilla-ai/otari/pull/1237) by [@daavoo](https://github.com/daavoo) ([`3c00bcb`](https://github.com/mozilla-ai/otari/commit/3c00bcb754846ccc167f1a6f1686fbd2fdbadb57))
- **dashboard:** Drop the welcome guide link on a hosted deployment in [#1250](https://github.com/mozilla-ai/otari/pull/1250) by [@khaledosman](https://github.com/khaledosman) ([`ab0bb65`](https://github.com/mozilla-ai/otari/commit/ab0bb654a34f26bbfefa8671a51fbf2917f7a1d6))
- **dashboard:** Offer one way to add an organization member in [#1249](https://github.com/mozilla-ai/otari/pull/1249) by [@khaledosman](https://github.com/khaledosman) ([`ad34441`](https://github.com/mozilla-ai/otari/commit/ad34441c37264f86eff13f585aea4fb360936131))
- **dashboard:** Stop the sign-up form flashing its background and swallowing the terms link in [#1251](https://github.com/mozilla-ai/otari/pull/1251) by [@khaledosman](https://github.com/khaledosman) ([`8d1ca97`](https://github.com/mozilla-ai/otari/commit/8d1ca977ec862a2d1e675f7e9d94acb5ee137298))
- **providers:** Let a tenant read the provider catalog in [#1215](https://github.com/mozilla-ai/otari/pull/1215) by [@khaledosman](https://github.com/khaledosman) ([`5ec79ea`](https://github.com/mozilla-ai/otari/commit/5ec79eacec4b79330f4d9e816fa97a8d0e3c5cef))
- **pricing:** Close hosted-credential gap in organization pricing overrides in [#1189](https://github.com/mozilla-ai/otari/pull/1189) by [@tbille](https://github.com/tbille) ([`15aca94`](https://github.com/mozilla-ai/otari/commit/15aca94f483ccbe8ece944c4f3c26108f8919526))
- **dashboard:** Claim a deployment for an operator who already has an address in [#1002](https://github.com/mozilla-ai/otari/pull/1002) by [@tbille](https://github.com/tbille) ([`5940130`](https://github.com/mozilla-ai/otari/commit/5940130cb6f73145436184c4de4974991239fd00))
- Escape "%" before handing a database URL to alembic's Config in [#1258](https://github.com/mozilla-ai/otari/pull/1258) by [@Sharlie89](https://github.com/Sharlie89) ([`5f17b1c`](https://github.com/mozilla-ai/otari/commit/5f17b1cad34da0e03593689ddad348c698ee7956))


### Features

- **web-fetch:** Part-1 add secure retrieval foundation in [#868](https://github.com/mozilla-ai/otari/pull/868) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`ea1a247`](https://github.com/mozilla-ai/otari/commit/ea1a24711dada4bf4240ee43e1e319dc1e30d17d))
- **guardrails:** List only the guardrails a hosted api reaches by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`160bb3d`](https://github.com/mozilla-ai/otari/commit/160bb3dbca9a5d1fce1d50c47f2533fcd3b15493))
- **web-fetch:** Part 2 migrate Search extraction in [#959](https://github.com/mozilla-ai/otari/pull/959) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`60479f5`](https://github.com/mozilla-ai/otari/commit/60479f5c23d60421f4b613415dd1ed4c4daf3312))
- **agent-gates:** Add a Hook Server endpoint for repo-owned policy checks in [#1206](https://github.com/mozilla-ai/otari/pull/1206) by [@agpituk](https://github.com/agpituk) ([`c849ffb`](https://github.com/mozilla-ai/otari/commit/c849ffb8778f277c776b496346fcb726d831333f))
- **observability:** Export database connection pool stats on /metrics in [#1242](https://github.com/mozilla-ai/otari/pull/1242) by [@daavoo](https://github.com/daavoo) ([`f30d001`](https://github.com/mozilla-ai/otari/commit/f30d001eb16f6512a5b14f12f257a07b949f67dc))
- **policy-checks:** Add command_match, a second Agent Gates gate type in [#1229](https://github.com/mozilla-ai/otari/pull/1229) by [@agpituk](https://github.com/agpituk) ([`8863803`](https://github.com/mozilla-ai/otari/commit/88638034ab739eaf4888004bbed608727453549e))


### Security

- **auth:** Stop is_superuser from bypassing tenant role checks in [#1014](https://github.com/mozilla-ai/otari/pull/1014) by [@tbille](https://github.com/tbille) ([`09cb17d`](https://github.com/mozilla-ai/otari/commit/09cb17d8d66adf169e691f5dd53325ecce1adcc0))



### New Contributors

- [@Sharlie89](https://github.com/Sharlie89) made their first contribution in [#1258](https://github.com/mozilla-ai/otari/pull/1258)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.6.1...v0.6.2
## [0.6.1](https://github.com/mozilla-ai/otari/releases/tag/v0.6.1) - 2026-09-15



### Bug Fixes

- **users:** Scope the users router to the caller's organization in [#1182](https://github.com/mozilla-ai/otari/pull/1182) by [@khaledosman](https://github.com/khaledosman) ([`e80d4d3`](https://github.com/mozilla-ai/otari/commit/e80d4d36c80b50432531a3762e9d4f785a321765))
- **dashboard:** Scope the key owner picker to the caller's organization in [#1180](https://github.com/mozilla-ai/otari/pull/1180) by [@khaledosman](https://github.com/khaledosman) ([`25dd554`](https://github.com/mozilla-ai/otari/commit/25dd5542951646fa07a58aeec0337400513c8cb6))
- **dashboard:** Scope the routing list to the selected workspace in [#1181](https://github.com/mozilla-ai/otari/pull/1181) by [@khaledosman](https://github.com/khaledosman) ([`957909e`](https://github.com/mozilla-ai/otari/commit/957909e5d52c065723242142d2c945310076a557))


### Features

- **dashboard:** Compose the deployment rail through the overlay seams in [#1183](https://github.com/mozilla-ai/otari/pull/1183) by [@khaledosman](https://github.com/khaledosman) ([`f6b7657`](https://github.com/mozilla-ai/otari/commit/f6b76571fa0524b863e5d0c791bf082b0b6a4a01))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.6.0...v0.6.1
## [0.6.0](https://github.com/mozilla-ai/otari/releases/tag/v0.6.0) - 2026-09-15



### Bug Fixes

- **dashboard:** Offer the activation setup guide to tenants, not only deployment operators in [#980](https://github.com/mozilla-ai/otari/pull/980) by [@khaledosman](https://github.com/khaledosman) ([`bb925a8`](https://github.com/mozilla-ai/otari/commit/bb925a8fac81e0067f16ab01e82669a2b7b1294f))
- **gateway:** Read a provider's real status when its response carries none in [#975](https://github.com/mozilla-ai/otari/pull/975) by [@daavoo](https://github.com/daavoo) ([`22f7c88`](https://github.com/mozilla-ai/otari/commit/22f7c88d942eee94e3c6b410907db4ed4093ee2e))
- **hybrid:** Forward Anthropic 1h cache-write tokens in usage reports in [#859](https://github.com/mozilla-ai/otari/pull/859) by [@AloysJehwin](https://github.com/AloysJehwin) ([`fd7b574`](https://github.com/mozilla-ai/otari/commit/fd7b574e2738cff7ed0158b23ffd97e9ef966ff0))
- **dashboard:** Remove bulk price editing from the models page in [#995](https://github.com/mozilla-ai/otari/pull/995) by [@jigjigjig](https://github.com/jigjigjig) ([`5ed641c`](https://github.com/mozilla-ai/otari/commit/5ed641ca4410ded5b717655585555d9a7c26a214))
- **dashboard:** Survive a bootstrap from an older gateway in [#962](https://github.com/mozilla-ai/otari/pull/962) by [@njbrake](https://github.com/njbrake) ([`1d3c8db`](https://github.com/mozilla-ai/otari/commit/1d3c8db6ef3a0668f13e14826b5b73c257e68ba1))
- **dashboard:** Align trailing actions to the input line in routing control rows in [#1003](https://github.com/mozilla-ai/otari/pull/1003) by [@jigjigjig](https://github.com/jigjigjig) ([`4ff5678`](https://github.com/mozilla-ai/otari/commit/4ff567841a3422dd7c468c52e99245196ef79fe3))
- **tests:** Accept an unexported card constant in the ceiling mirror checks in [#1013](https://github.com/mozilla-ai/otari/pull/1013) by [@njbrake](https://github.com/njbrake) ([`5ea6a62`](https://github.com/mozilla-ai/otari/commit/5ea6a62a1328d4efa5fcc2f667a5a76973fade5f))
- **tools:** Enforce the web-search max_uses cap in every format in [#905](https://github.com/mozilla-ai/otari/pull/905) by [@mikemikimike](https://github.com/mikemikimike) ([`cde244c`](https://github.com/mozilla-ai/otari/commit/cde244c0728910dded28ecca7a6ea49c00fa0795))
- **auth:** Check the OAuth state server-side and turn PKCE on in [#1000](https://github.com/mozilla-ai/otari/pull/1000) by [@daavoo](https://github.com/daavoo) ([`dbd917a`](https://github.com/mozilla-ai/otari/commit/dbd917a43ade20ebf061a3cfdef14ec7d8a9f2b1))
- **dashboard:** Stop the create-workspace modal rendering empty in [#1007](https://github.com/mozilla-ai/otari/pull/1007) by [@khaledosman](https://github.com/khaledosman) ([`a5e793a`](https://github.com/mozilla-ai/otari/commit/a5e793a00807cd92e1f24c81c07d9118b2aea86d))
- **keys:** Conceal an issued key until the operator asks to see it in [#1016](https://github.com/mozilla-ai/otari/pull/1016) by [@khaledosman](https://github.com/khaledosman) ([`3c19010`](https://github.com/mozilla-ai/otari/commit/3c19010f661aaa88d808e5f6e51e660062377b50))
- **dashboard:** Keep the measuring harness out of the published catalog in [#1024](https://github.com/mozilla-ai/otari/pull/1024) by [@khaledosman](https://github.com/khaledosman) ([`e4fc71f`](https://github.com/mozilla-ai/otari/commit/e4fc71f223fe9e2ba431d5ee404a0610c2625875))
- **dashboard:** Stop every catalog story querying the real gateway in [#1022](https://github.com/mozilla-ai/otari/pull/1022) by [@khaledosman](https://github.com/khaledosman) ([`b0dd15a`](https://github.com/mozilla-ai/otari/commit/b0dd15a0077dae9382bc98a57ef88e8826b0c61f))
- **dashboard:** Render the published catalog at the path it is served from in [#1029](https://github.com/mozilla-ai/otari/pull/1029) by [@khaledosman](https://github.com/khaledosman) ([`1399555`](https://github.com/mozilla-ai/otari/commit/139955584b83807c15dff4e39a0636e9e46daae3))
- **dashboard:** Put the organization rename behind a confirming dialog in [#1030](https://github.com/mozilla-ai/otari/pull/1030) by [@khaledosman](https://github.com/khaledosman) ([`5529a0e`](https://github.com/mozilla-ai/otari/commit/5529a0eed07a75dcb9c32f3a528425dba916558e))
- **dashboard:** Put every record deletion behind a confirm dialog in [#1034](https://github.com/mozilla-ai/otari/pull/1034) by [@khaledosman](https://github.com/khaledosman) ([`a2942ab`](https://github.com/mozilla-ai/otari/commit/a2942abcfccb244c9123f2f728a1b7f139f55f2b))
- **dashboard:** Say why a dropdown is empty, and share one combo box in [#1039](https://github.com/mozilla-ai/otari/pull/1039) by [@khaledosman](https://github.com/khaledosman) ([`96dccc4`](https://github.com/mozilla-ai/otari/commit/96dccc4292cbab7207d499f78b293cb7345eb032))
- **config:** Describe data_plane_url against the API root it is suffixed with in [#1069](https://github.com/mozilla-ai/otari/pull/1069) by [@peteski22](https://github.com/peteski22) ([`eb9a783`](https://github.com/mozilla-ai/otari/commit/eb9a7838a6e754cb9281e2bed8918ca384ae420b))
- **dashboard:** Carry focus through ListDetail's column swap in [#1072](https://github.com/mozilla-ai/otari/pull/1072) by [@khaledosman](https://github.com/khaledosman) ([`b25c1f8`](https://github.com/mozilla-ai/otari/commit/b25c1f8dd7769e6e0d200b818a18c539ca599b53))
- **dashboard:** Show people by name in the user pickers, not their UUIDs in [#1051](https://github.com/mozilla-ai/otari/pull/1051) by [@khaledosman](https://github.com/khaledosman) ([`057d715`](https://github.com/mozilla-ai/otari/commit/057d715d650593495cd07d40edebb7d2a4333199))
- **dashboard:** Key Storybook's API mock on the API root in [#1052](https://github.com/mozilla-ai/otari/pull/1052) by [@jigjigjig](https://github.com/jigjigjig) ([`199a1f3`](https://github.com/mozilla-ai/otari/commit/199a1f3f69ab029f47b2d72f5ce9edc9c2198e06))
- **dashboard:** Line the passkey button up with the field it submits in [#1084](https://github.com/mozilla-ai/otari/pull/1084) by [@jigjigjig](https://github.com/jigjigjig) ([`0d64c5a`](https://github.com/mozilla-ai/otari/commit/0d64c5ae27a8b37c3a5c9c5ffde90f27c4c04e01))
- **dashboard:** Re-seed guardrail parameters when the profile changes in [#1086](https://github.com/mozilla-ai/otari/pull/1086) by [@khaledosman](https://github.com/khaledosman) ([`3a44606`](https://github.com/mozilla-ai/otari/commit/3a44606bf2f1328dbc70822051bc83539e662c2d))
- **dashboard:** Let the tools pages fill the page column in [#1090](https://github.com/mozilla-ai/otari/pull/1090) by [@khaledosman](https://github.com/khaledosman) ([`f4eb3a7`](https://github.com/mozilla-ai/otari/commit/f4eb3a7bedd8b3def922b404574e89611ec56ae0))
- **dashboard:** Use Otari branding and page-specific tab titles in [#1097](https://github.com/mozilla-ai/otari/pull/1097) by [@jigjigjig](https://github.com/jigjigjig) ([`34ef833`](https://github.com/mozilla-ai/otari/commit/34ef83361ef225f182946178d9ba9a41f46fcdb1))
- **dashboard:** Open every row Edit in a form dialog in [#1102](https://github.com/mozilla-ai/otari/pull/1102) by [@khaledosman](https://github.com/khaledosman) ([`aac0e19`](https://github.com/mozilla-ai/otari/commit/aac0e198349e8059ebb7c89f3aefbb4756e9e9f0))
- **dashboard:** Give every settings row one control lane in [#1100](https://github.com/mozilla-ai/otari/pull/1100) by [@khaledosman](https://github.com/khaledosman) ([`ddb7e77`](https://github.com/mozilla-ai/otari/commit/ddb7e77704d6154d506251fc4187d09d85d14fb9))
- **dashboard:** Open a tooltip in 300ms rather than HeroUI's 1.5s in [#1123](https://github.com/mozilla-ai/otari/pull/1123) by [@jigjigjig](https://github.com/jigjigjig) ([`5e79222`](https://github.com/mozilla-ai/otari/commit/5e79222c2e233f9c611405fdf8db99ad3396befd))
- **dashboard:** Link the exhausted member dialog to Members & roles in [#1136](https://github.com/mozilla-ai/otari/pull/1136) by [@jigjigjig](https://github.com/jigjigjig) ([`ca795f7`](https://github.com/mozilla-ai/otari/commit/ca795f7cada4c04ae181451209a1d009f183de88))
- Point the OAuth callback and emailed links at the interface's own origin in [#1139](https://github.com/mozilla-ai/otari/pull/1139) by [@peteski22](https://github.com/peteski22) ([`ca84000`](https://github.com/mozilla-ai/otari/commit/ca84000fd86185b4964b0f415a36cec98dd46b43))
- **dashboard:** Suggest the real models and provider instances in three dialogs in [#1151](https://github.com/mozilla-ai/otari/pull/1151) by [@khaledosman](https://github.com/khaledosman) ([`2e53cb1`](https://github.com/mozilla-ai/otari/commit/2e53cb16a588f203552b2f4780a5137dfa7fa07b))
- **dashboard:** Name an unnamed budget by what it caps, not by its id in [#1150](https://github.com/mozilla-ai/otari/pull/1150) by [@khaledosman](https://github.com/khaledosman) ([`e70649c`](https://github.com/mozilla-ai/otari/commit/e70649ca968acd3f0fe73c774f63671017b495a3))
- **dashboard:** Draw a placeholder as a hint, not as a saved default in [#1154](https://github.com/mozilla-ai/otari/pull/1154) by [@khaledosman](https://github.com/khaledosman) ([`157bf3d`](https://github.com/mozilla-ai/otari/commit/157bf3df6e8047a0b9c60edcba0abe30f59361f9))
- **dashboard:** Name the person behind a user id on Usage, Activity and Budgets in [#1155](https://github.com/mozilla-ai/otari/pull/1155) by [@khaledosman](https://github.com/khaledosman) ([`03f8f59`](https://github.com/mozilla-ai/otari/commit/03f8f59ae8a166239f5cffb03713ae595f5157ee))
- **dashboard:** Conceal API keys by default and align key controls in [#1161](https://github.com/mozilla-ai/otari/pull/1161) by [@jigjigjig](https://github.com/jigjigjig) ([`ba5c597`](https://github.com/mozilla-ai/otari/commit/ba5c59795e28ee4ba0a65cd4a82db99bca8c7d08))
- **dashboard:** Make KPI sparklines non-interactive in [#1163](https://github.com/mozilla-ai/otari/pull/1163) by [@jigjigjig](https://github.com/jigjigjig) ([`71e000f`](https://github.com/mozilla-ai/otari/commit/71e000f0b769ed8a428b0a0224cedda229b7c136))
- **dashboard:** Match a deployment-supplied model listed under its legacy key in [#1168](https://github.com/mozilla-ai/otari/pull/1168) by [@khaledosman](https://github.com/khaledosman) ([`00c979b`](https://github.com/mozilla-ai/otari/commit/00c979b6c104bfa760ee13ec82244c38c8250a56))
- **dashboard:** Restore activation feedback and center the success burst in [#1167](https://github.com/mozilla-ai/otari/pull/1167) by [@jigjigjig](https://github.com/jigjigjig) ([`29330cc`](https://github.com/mozilla-ai/otari/commit/29330cc76ca225b8fe5501fb766aa3ed5ed76205))
- **dashboard:** Remove activity chart tooltip lag in [#1169](https://github.com/mozilla-ai/otari/pull/1169) by [@jigjigjig](https://github.com/jigjigjig) ([`7e05eff`](https://github.com/mozilla-ai/otari/commit/7e05eff2cd15700a0083131e21e6cc80c0bc8459))


### Features

- **dashboard:** Ask each provider for the credential fields it needs in [#971](https://github.com/mozilla-ai/otari/pull/971) by [@khaledosman](https://github.com/khaledosman) ([`1b96b31`](https://github.com/mozilla-ai/otari/commit/1b96b31aaf9971b35bd9e5a2d8831f8f11046d0c))
- **dashboard:** Give the tenant Overview the budget signal it had none of in [#986](https://github.com/mozilla-ai/otari/pull/986) by [@khaledosman](https://github.com/khaledosman) ([`c7424db`](https://github.com/mozilla-ai/otari/commit/c7424db94a292661fcc971fd3b7684091aecb814))
- **cli:** Add otari import claude-code to backfill transcript usage in [#966](https://github.com/mozilla-ai/otari/pull/966) by [@shoemoney](https://github.com/shoemoney) ([`280dd97`](https://github.com/mozilla-ai/otari/commit/280dd972f7601be17c036b673e1952f7e495403f))
- **config:** Name the API and OTLP mount roots once in [#1005](https://github.com/mozilla-ai/otari/pull/1005) by [@peteski22](https://github.com/peteski22) ([`ddd1ff4`](https://github.com/mozilla-ai/otari/commit/ddd1ff4954a64caa4b5d5f56c432e232a60e372a))
- **dashboard:** Give a workspace's provider-key overrides and model restrictions a surface in [#983](https://github.com/mozilla-ai/otari/pull/983) by [@khaledosman](https://github.com/khaledosman) ([`5b0d202`](https://github.com/mozilla-ai/otari/commit/5b0d2022fae9ac7c7cc58d86478fd63fb0d7f0de))
- **dashboard:** Rebuild the Web search page on an autosaving row grammar in [#985](https://github.com/mozilla-ai/otari/pull/985) by [@jigjigjig](https://github.com/jigjigjig) ([`6405ff3`](https://github.com/mozilla-ai/otari/commit/6405ff341d2d5653e9906e6678767cbdc979bd1a))
- **errors:** Return the provider's own message on a rate-limited request by [@daavoo](https://github.com/daavoo) ([`8a66b66`](https://github.com/mozilla-ai/otari/commit/8a66b6674d06d14c453763de2ae257c836a56089))
- **errors:** Forward the upstream Retry-After on a rate-limited request by [@daavoo](https://github.com/daavoo) ([`3a21d7d`](https://github.com/mozilla-ai/otari/commit/3a21d7d1aedace6458bd94c7386ba04e69305e71))
- **dashboard:** Extract a design system layer with a published catalog in [#970](https://github.com/mozilla-ai/otari/pull/970) by [@khaledosman](https://github.com/khaledosman) ([`8e971fe`](https://github.com/mozilla-ai/otari/commit/8e971feb2fae9b275306cad15fc72703bf4f2680))
- **mcp:** Replace inline MCP execution with stored-server endpoints in [#812](https://github.com/mozilla-ai/otari/pull/812) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`8da3c86`](https://github.com/mozilla-ai/otari/commit/8da3c8625b285f0343884da88a17473b6f4a9197))
- **dashboard:** Add FormDialog, the one surface every create form opens in in [#1032](https://github.com/mozilla-ai/otari/pull/1032) by [@jigjigjig](https://github.com/jigjigjig) ([`207008d`](https://github.com/mozilla-ai/otari/commit/207008d632c4a37c3d8121451c615857b4f36912))
- **BREAKING:** **api:** Mount the API under /api/v1 and OTLP ingest under /otlp in [#1026](https://github.com/mozilla-ai/otari/pull/1026) by [@peteski22](https://github.com/peteski22) ([`510c8ed`](https://github.com/mozilla-ai/otari/commit/510c8ed311faa3dc69feaa3aeacda5f6a641656b))
- **BREAKING:** **api:** Name operations by tag and handler, not by path in [#1050](https://github.com/mozilla-ai/otari/pull/1050) by [@peteski22](https://github.com/peteski22) ([`f0b2ae5`](https://github.com/mozilla-ai/otari/commit/f0b2ae5842d8056960f3e7c015af59b557e26a3f))
- **dashboard:** Add ListDetail, the list-and-detail page frame in [#1054](https://github.com/mozilla-ai/otari/pull/1054) by [@khaledosman](https://github.com/khaledosman) ([`f818382`](https://github.com/mozilla-ai/otari/commit/f81838227057a20c9b67011f880e9836c436b40d))
- **guardrails:** Pick a profile and its options instead of typing them in [#972](https://github.com/mozilla-ai/otari/pull/972) by [@khaledosman](https://github.com/khaledosman) ([`98ac172`](https://github.com/mozilla-ai/otari/commit/98ac172b4a8da0ced1185f365e77d1552228a7db))
- **dashboard:** Move the keys page's one-time secret into FormDialog in [#1037](https://github.com/mozilla-ai/otari/pull/1037) by [@jigjigjig](https://github.com/jigjigjig) ([`c2b3321`](https://github.com/mozilla-ai/otari/commit/c2b33212e3abb2919eef074db5ce88d0ef467150))
- **dashboard:** Move the routing policy form into FormDialog in [#1038](https://github.com/mozilla-ai/otari/pull/1038) by [@jigjigjig](https://github.com/jigjigjig) ([`73d5ec2`](https://github.com/mozilla-ai/otari/commit/73d5ec28101d7bd614bd5f8b263f762b58f09411))
- **dashboard:** Move the budget form into FormDialog in [#1040](https://github.com/mozilla-ai/otari/pull/1040) by [@jigjigjig](https://github.com/jigjigjig) ([`185193b`](https://github.com/mozilla-ai/otari/commit/185193b9cc9223d15aa2ee0729ca5dfd2d74f87a))
- **dashboard:** Move both workspace creates and the organization one into FormDialog in [#1041](https://github.com/mozilla-ai/otari/pull/1041) by [@jigjigjig](https://github.com/jigjigjig) ([`eff99e0`](https://github.com/mozilla-ai/otari/commit/eff99e07997804e5b034a43a1363d2736766c219))
- **dashboard:** Move the add-provider form into FormDialog in [#1045](https://github.com/mozilla-ai/otari/pull/1045) by [@jigjigjig](https://github.com/jigjigjig) ([`194033e`](https://github.com/mozilla-ai/otari/commit/194033e334f6f3553f135b135845a04392e653cc))
- **dashboard:** Move the organization provider-key form into FormDialog in [#1048](https://github.com/mozilla-ai/otari/pull/1048) by [@jigjigjig](https://github.com/jigjigjig) ([`96c81c3`](https://github.com/mozilla-ai/otari/commit/96c81c3204027a5932e88878275c50cf1f9790f4))
- **dashboard:** Move the domain claim form into FormDialog in [#1062](https://github.com/mozilla-ai/otari/pull/1062) by [@jigjigjig](https://github.com/jigjigjig) ([`4d429ad`](https://github.com/mozilla-ai/otari/commit/4d429add1ba48062120fa672fee9d5dac774439c))
- **dashboard:** Move the member add and invite forms into FormDialog in [#1068](https://github.com/mozilla-ai/otari/pull/1068) by [@jigjigjig](https://github.com/jigjigjig) ([`85b915b`](https://github.com/mozilla-ai/otari/commit/85b915bb01ecb81f0229b721186060cb6c8d8a4c))
- **dashboard:** Put the two Tools creation forms in a dialog in [#1071](https://github.com/mozilla-ai/otari/pull/1071) by [@jigjigjig](https://github.com/jigjigjig) ([`5855af3`](https://github.com/mozilla-ai/otari/commit/5855af3507c6975bc77e6f6f21819591a62e2de9))
- **dashboard:** Let a routing policy be created for several users at once in [#1056](https://github.com/mozilla-ai/otari/pull/1056) by [@khaledosman](https://github.com/khaledosman) ([`451bc2d`](https://github.com/mozilla-ai/otari/commit/451bc2d8981f22ba1b86dd0640ba7deddc4adb9e))
- **dashboard:** Move the last six forms out of AlertDialog in [#1074](https://github.com/mozilla-ai/otari/pull/1074) by [@jigjigjig](https://github.com/jigjigjig) ([`8bf84da`](https://github.com/mozilla-ai/otari/commit/8bf84da112eab2439283136ce6c00e3d79b251ca))
- **dashboard:** Give every table row action a glyph instead of a word in [#1089](https://github.com/mozilla-ai/otari/pull/1089) by [@khaledosman](https://github.com/khaledosman) ([`9a14cf3`](https://github.com/mozilla-ai/otari/commit/9a14cf35b7a5fd2df8b246a3fb8d2e61c3f72ea1))
- **auth:** Always offer password sign-in, and open signup where configured in [#1092](https://github.com/mozilla-ai/otari/pull/1092) by [@khaledosman](https://github.com/khaledosman) ([`5c4c1b0`](https://github.com/mozilla-ai/otari/commit/5c4c1b0caff5ba992236dc4b681c08b64dd61fab))
- **dashboard:** Add animated background to login and signup in [#1093](https://github.com/mozilla-ai/otari/pull/1093) by [@jigjigjig](https://github.com/jigjigjig) ([`cb7b848`](https://github.com/mozilla-ai/otari/commit/cb7b84835114a7a638ec1d36199583ca2ba8be13))
- **dashboard:** Restore the first-run flow as a guided sheet in [#1101](https://github.com/mozilla-ai/otari/pull/1101) by [@khaledosman](https://github.com/khaledosman) ([`7062690`](https://github.com/mozilla-ai/otari/commit/706269043c755720de82c07057671cbef0a365ae))
- **guardrails:** Build a catalog of the guardrails otari ships by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`932a2fa`](https://github.com/mozilla-ai/otari/commit/932a2faef522cca0bb788586545c2a525cf1085d))
- **api:** Serve the built-in guardrail catalog in [#1116](https://github.com/mozilla-ai/otari/pull/1116) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`be5b7a6`](https://github.com/mozilla-ai/otari/commit/be5b7a6921adf8d77becf7096718e717b77adf30))
- **dashboard:** Bring back the Playground in [#1131](https://github.com/mozilla-ai/otari/pull/1131) by [@khaledosman](https://github.com/khaledosman) ([`e8153f2`](https://github.com/mozilla-ai/otari/commit/e8153f2c2a51b49f3262cd6af04884bd3a40a893))
- **dashboard:** Make a workspace's provider-key overrides usable in [#1143](https://github.com/mozilla-ai/otari/pull/1143) by [@khaledosman](https://github.com/khaledosman) ([`d95197c`](https://github.com/mozilla-ai/otari/commit/d95197c36e44b288ea202c43ccf59b3106cf153d))
- **dashboard:** Show both ends of an API key, plus fixes from a release-readiness pass in [#1142](https://github.com/mozilla-ai/otari/pull/1142) by [@jigjigjig](https://github.com/jigjigjig) ([`e6d1184`](https://github.com/mozilla-ai/otari/commit/e6d1184118dc841651db2411fecad73f79da1958))
- **dashboard:** Let people set the name they are known by in [#1162](https://github.com/mozilla-ai/otari/pull/1162) by [@khaledosman](https://github.com/khaledosman) ([`17ba56b`](https://github.com/mozilla-ai/otari/commit/17ba56bec9c7b4b5d3649c8641fb80f79ca5dd28))
- **gateway:** Record time-to-first-token on the streaming path in [#1099](https://github.com/mozilla-ai/otari/pull/1099) by [@AmirF194](https://github.com/AmirF194) ([`83167bf`](https://github.com/mozilla-ai/otari/commit/83167bf3cc9133df1b7afb0e884903186f918093))
- **catalog:** Group the model catalog by model, with one offering per provider in [#1015](https://github.com/mozilla-ai/otari/pull/1015) by [@njbrake](https://github.com/njbrake) ([`76d88d9`](https://github.com/mozilla-ai/otari/commit/76d88d96f5fe9a484c9d7b223946d169b9a4d6db))


### Security

- **guardrails:** Mask secret organization guardrail parameters in [#1088](https://github.com/mozilla-ai/otari/pull/1088) by [@khaledosman](https://github.com/khaledosman) ([`1f09106`](https://github.com/mozilla-ai/otari/commit/1f09106254c02be191551410572424270c2f04b4))
- Refuse an organization rate override for a deployment-supplied model in [#1164](https://github.com/mozilla-ai/otari/pull/1164) by [@khaledosman](https://github.com/khaledosman) ([`335afb5`](https://github.com/mozilla-ai/otari/commit/335afb5ea0f260fd9d61f850efe0115f37732061))



### New Contributors

- [@daavoo](https://github.com/daavoo) made their first contribution in [#1019](https://github.com/mozilla-ai/otari/pull/1019)
- [@mikemikimike](https://github.com/mikemikimike) made their first contribution in [#905](https://github.com/mozilla-ai/otari/pull/905)
- [@ZhiXia-coder](https://github.com/ZhiXia-coder) made their first contribution in [#788](https://github.com/mozilla-ai/otari/pull/788)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.5.1...v0.6.0
## [0.5.1](https://github.com/mozilla-ai/otari/releases/tag/v0.5.1) - 2026-09-08



### Bug Fixes

- **a11y:** Stop sidebar nav disclosures from emitting document headings in [#951](https://github.com/mozilla-ai/otari/pull/951) by [@AloysJehwin](https://github.com/AloysJehwin) ([`8722739`](https://github.com/mozilla-ai/otari/commit/87227391fb2b1114611dcdfe6319aa5e02d143a6))
- **lint:** Strip block comments before matching arbitrary font-size rule in [#941](https://github.com/mozilla-ai/otari/pull/941) by [@AloysJehwin](https://github.com/AloysJehwin) ([`3146bea`](https://github.com/mozilla-ai/otari/commit/3146bea94de73004d5facca3f82d15359783870c))
- **settings:** Prevent database_url value from overflowing Settings card in [#943](https://github.com/mozilla-ai/otari/pull/943) by [@AloysJehwin](https://github.com/AloysJehwin) ([`83d4c24`](https://github.com/mozilla-ai/otari/commit/83d4c2410ef5068835e396224b9cd794028ecb0d))
- **gateway:** Let the platform health probe reach a route outside base_url's own path in [#964](https://github.com/mozilla-ai/otari/pull/964) by [@macaab26](https://github.com/macaab26) ([`2e0f885`](https://github.com/mozilla-ai/otari/commit/2e0f88501011c48de112b576d0c09dd44c1b8e12))


**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.5.0...v0.5.1
## [0.5.0](https://github.com/mozilla-ai/otari/releases/tag/v0.5.0) - 2026-09-08



### Bug Fixes

- **providers:** Honor the optional API key for keyless custom endpoints in [#423](https://github.com/mozilla-ai/otari/pull/423) by [@njbrake](https://github.com/njbrake) ([`5fa80d0`](https://github.com/mozilla-ai/otari/commit/5fa80d0571346ed9ae3f760c5931be949feaa38b))
- **dashboard:** Accessibility and UX polish pass in [#435](https://github.com/mozilla-ai/otari/pull/435) by [@njbrake](https://github.com/njbrake) ([`b153949`](https://github.com/mozilla-ai/otari/commit/b15394939d5180007b8d76ff307d7bcf221c9f8c))
- **dashboard:** Address timeline review follow-ups from #445 in [#453](https://github.com/mozilla-ai/otari/pull/453) by [@njbrake](https://github.com/njbrake) ([`75556a9`](https://github.com/mozilla-ai/otari/commit/75556a954968ad271bcb7878a9f022ff4eff2e9a))
- **dashboard:** Distinguish a missing /models endpoint from an unreachable provider in [#454](https://github.com/mozilla-ai/otari/pull/454) by [@njbrake](https://github.com/njbrake) ([`ab4d3ca`](https://github.com/mozilla-ai/otari/commit/ab4d3ca25788adc858a449592960004345c2f939))
- **providers:** Gate provider api_base write path behind SSRF check in [#444](https://github.com/mozilla-ai/otari/pull/444) by [@njbrake](https://github.com/njbrake) ([`cb5d6ec`](https://github.com/mozilla-ai/otari/commit/cb5d6ecafb648eed27b5f9a19c641e5adc22d42c))
- **otlp:** Price imported cache creation at the 5m rate, not 1h in [#468](https://github.com/mozilla-ai/otari/pull/468) by [@njbrake](https://github.com/njbrake) ([`ad4b815`](https://github.com/mozilla-ai/otari/commit/ad4b815d9815c5ae6cce997c2576a427b059564d))
- **models:** Let a keyless local provider opt into discovery in [#471](https://github.com/mozilla-ai/otari/pull/471) by [@njbrake](https://github.com/njbrake) ([`6872df3`](https://github.com/mozilla-ai/otari/commit/6872df3603782831692e59a1d49a1addad4dcfef))
- **pricing:** Follow genai-prices to the live v2 price feed in [#466](https://github.com/mozilla-ai/otari/pull/466) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`3773675`](https://github.com/mozilla-ai/otari/commit/3773675884e13c56b01e1b5010efce2ecc367ea6))
- **dashboard:** Clear a provider's connection-test result when it changes in [#467](https://github.com/mozilla-ai/otari/pull/467) by [@njbrake](https://github.com/njbrake) ([`2286e0a`](https://github.com/mozilla-ai/otari/commit/2286e0a20d6d34af7e4bc0f01c05aa4acdb00bfa))
- **lint:** Apply every enclosing layer's rules in the architecture check in [#476](https://github.com/mozilla-ai/otari/pull/476) by [@njbrake](https://github.com/njbrake) ([`e4c79d1`](https://github.com/mozilla-ai/otari/commit/e4c79d14ca5345221a2d59f4a272cdb8ef887b1b))
- **errors:** Classify provider billing exhaustion instead of calling it a bad request in [#483](https://github.com/mozilla-ai/otari/pull/483) by [@njbrake](https://github.com/njbrake) ([`fc41d02`](https://github.com/mozilla-ai/otari/commit/fc41d025906c17ffbc241dba3f1817458ec48590))
- **hybrid:** Prevent pending cost calculations when fallback attempts stop in [#498](https://github.com/mozilla-ai/otari/pull/498) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`60864af`](https://github.com/mozilla-ai/otari/commit/60864af7478723c328e28c38f6411759a3264704))
- **dashboard:** Correct the routing copy for mid-plan stops and unloaded plans in [#507](https://github.com/mozilla-ai/otari/pull/507) by [@njbrake](https://github.com/njbrake) ([`e7edbdf`](https://github.com/mozilla-ai/otari/commit/e7edbdf1e967472a05b5b51bb289d3c4fe0998bd))
- **dashboard:** Open the onboarding quickstart link in a new tab in [#508](https://github.com/mozilla-ai/otari/pull/508) by [@njbrake](https://github.com/njbrake) ([`ef9312e`](https://github.com/mozilla-ai/otari/commit/ef9312e955dbcebfb4989f0c2b296d8a290ca034))
- **dashboard:** Report a failed provider query on the Overview page in [#509](https://github.com/mozilla-ai/otari/pull/509) by [@njbrake](https://github.com/njbrake) ([`7b56ce7`](https://github.com/mozilla-ai/otari/commit/7b56ce75c3e3ad248102854b4b808bcd00cef385))
- **hybrid:** Re-raise CancelledError in platform attempt walker in [#511](https://github.com/mozilla-ai/otari/pull/511) by [@njbrake](https://github.com/njbrake) ([`e7d9370`](https://github.com/mozilla-ai/otari/commit/e7d937077522383148e608bd60bff3baf62bd111))
- **sdk-codegen:** Allow non_snake_case in the generated Rust core in [#515](https://github.com/mozilla-ai/otari/pull/515) by [@njbrake](https://github.com/njbrake) ([`65ada5f`](https://github.com/mozilla-ai/otari/commit/65ada5f1b7c791f64ce81414e923b9f3d5251608))
- **sdk-codegen:** Make the gateway the source of truth for endpoint coverage in [#516](https://github.com/mozilla-ai/otari/pull/516) by [@njbrake](https://github.com/njbrake) ([`af2137c`](https://github.com/mozilla-ai/otari/commit/af2137cabe0ffbc3c85445467a15704ec989dfe8))
- **ci:** Flag regen PRs on failing checks, not just age in [#518](https://github.com/mozilla-ai/otari/pull/518) by [@njbrake](https://github.com/njbrake) ([`f9c59f7`](https://github.com/mozilla-ai/otari/commit/f9c59f7a22adf47f5e6a1e3aeecf2def2a6dc1ac))
- **errors:** Return the provider's own message on a caller-fault rejection in [#537](https://github.com/mozilla-ai/otari/pull/537) by [@njbrake](https://github.com/njbrake) ([`8b4f2b4`](https://github.com/mozilla-ai/otari/commit/8b4f2b4e2e045f7c180208b7a7f488ad151a4de8))
- **billing:** Record charge lines for embeddings, images, moderations, and rerank in [#542](https://github.com/mozilla-ai/otari/pull/542) by [@AmirF194](https://github.com/AmirF194) ([`98cf54f`](https://github.com/mozilla-ai/otari/commit/98cf54f1e0ae090effcd166d15c36e9290af9416))
- **router:** Match routing-memory scores on canonical model identity in [#547](https://github.com/mozilla-ai/otari/pull/547) by [@njbrake](https://github.com/njbrake) ([`f75e5b0`](https://github.com/mozilla-ai/otari/commit/f75e5b0eac77d488fd29cc7a6e867f18a6333a31))
- **routing:** Fall back on every provider failure in [#546](https://github.com/mozilla-ai/otari/pull/546) by [@njbrake](https://github.com/njbrake) ([`0024769`](https://github.com/mozilla-ai/otari/commit/002476920daee6507ab8e907a26654c6d794dbef))
- **billing:** Audio charge lines, no token defaults on non-token routes in [#550](https://github.com/mozilla-ai/otari/pull/550) by [@njbrake](https://github.com/njbrake) ([`1ab8a4b`](https://github.com/mozilla-ai/otari/commit/1ab8a4bd6d47fd4da964cafe570624715b4bf734))
- **dashboard:** Stop the expanded table row remounting on every poll in [#558](https://github.com/mozilla-ai/otari/pull/558) by [@njbrake](https://github.com/njbrake) ([`ee2aadd`](https://github.com/mozilla-ai/otari/commit/ee2aadd7971741ed572ef1e6c0e7f86d5d038770))
- **pricing:** Match genai-prices defaults for renamed instances and vendor-prefixed models in [#559](https://github.com/mozilla-ai/otari/pull/559) by [@pss-julien](https://github.com/pss-julien) ([`c0cff4a`](https://github.com/mozilla-ai/otari/commit/c0cff4a0855fda2f94937dba2814be08df03bbee))
- **chat:** Forward service_tier to the provider instead of dropping it in [#561](https://github.com/mozilla-ai/otari/pull/561) by [@pss-julien](https://github.com/pss-julien) ([`17c8a8d`](https://github.com/mozilla-ai/otari/commit/17c8a8d18719833398f446907aedb23daca2d8b9))
- **models:** Tolerate a provider that reports no model `created` in [#562](https://github.com/mozilla-ai/otari/pull/562) by [@pss-julien](https://github.com/pss-julien) ([`659fa79`](https://github.com/mozilla-ai/otari/commit/659fa7964e685cb66a3c0c8529a63b57060f0c35))
- **dashboard:** Fit the share card's hero to its value and rebuild the wide layout in [#566](https://github.com/mozilla-ai/otari/pull/566) by [@njbrake](https://github.com/njbrake) ([`4c7be2f`](https://github.com/mozilla-ai/otari/commit/4c7be2fe00f3dfab47f2968927630c13fc33ed2d))
- **usage:** Pin offset-less usage window bounds to UTC in [#570](https://github.com/mozilla-ai/otari/pull/570) by [@njbrake](https://github.com/njbrake) ([`cd58170`](https://github.com/mozilla-ai/otari/commit/cd58170e8cc76a7c62435933d7907ff7b28087ce))
- **web-search:** Serialize extraction and return its retained heap in [#571](https://github.com/mozilla-ai/otari/pull/571) by [@njbrake](https://github.com/njbrake) ([`1e5e908`](https://github.com/mozilla-ai/otari/commit/1e5e908a2ed45cc44409e6c23ea7a675562a581c))
- **dashboard:** Bound and await sign-out so it can't clobber a fresh sign-in in [#573](https://github.com/mozilla-ai/otari/pull/573) by [@champ18ion](https://github.com/champ18ion) ([`c106d63`](https://github.com/mozilla-ai/otari/commit/c106d635d257b5cf46c5684f9024d6ffcbfafd43))
- Emit Node-compatible imports in TypeScript SDK codegen in [#575](https://github.com/mozilla-ai/otari/pull/575) by [@Copilot](https://github.com/Copilot) ([`9458131`](https://github.com/mozilla-ai/otari/commit/9458131764a90968c9369d83a909bc576cfb9bdf))
- **code-execution:** Three wrong verdicts in the conformance check in [#602](https://github.com/mozilla-ai/otari/pull/602) by [@khaledosman](https://github.com/khaledosman) ([`ead01fc`](https://github.com/mozilla-ai/otari/commit/ead01fc5619d80fed13d8873afc22ddda73df0d4))
- **e2e:** Wait for the provider form to close, not for a button to be relabeled in [#612](https://github.com/mozilla-ai/otari/pull/612) by [@njbrake](https://github.com/njbrake) ([`5522263`](https://github.com/mozilla-ai/otari/commit/5522263e733e48605720f79772f994805213da45))
- **auth:** Move the API key format check off the verify path in [#665](https://github.com/mozilla-ai/otari/pull/665) by [@njbrake](https://github.com/njbrake) ([`49aeeeb`](https://github.com/mozilla-ai/otari/commit/49aeeeb3b6133c6508ae5d818227f27bc6f6bf6f))
- **migrations:** Rejoin the two Alembic heads so upgrades run again in [#673](https://github.com/mozilla-ai/otari/pull/673) by [@khaledosman](https://github.com/khaledosman) ([`e798d3e`](https://github.com/mozilla-ai/otari/commit/e798d3eb9859fc46720f4210aae34de2a71be8d4))
- **batches:** Price a batch one request at a time by [@njbrake](https://github.com/njbrake) ([`0b40722`](https://github.com/mozilla-ai/otari/commit/0b407224259cddaa8f698396a802e133466a2825))
- **pricing:** Round a batch once, and coerce every rate reader by [@njbrake](https://github.com/njbrake) ([`e44c432`](https://github.com/mozilla-ai/otari/commit/e44c43253d0d5a9c6b0d6e7c11bc202f5aa36ca9))
- **pricing:** Chain the money migration onto the current head by [@njbrake](https://github.com/njbrake) ([`5c2f348`](https://github.com/mozilla-ai/otari/commit/5c2f34843c0ba314bd13b7805efd90e07454302a))
- **pricing:** Keep cached tokens in batch pricing, reserve the dearest rate in [#683](https://github.com/mozilla-ai/otari/pull/683) by [@njbrake](https://github.com/njbrake) ([`6c4f83a`](https://github.com/mozilla-ai/otari/commit/6c4f83a704778814bd18550845e429f1ec2febb0))
- **mail:** Correct three comments that describe code this PR changed by [@njbrake](https://github.com/njbrake) ([`dbe5cf2`](https://github.com/mozilla-ai/otari/commit/dbe5cf2cf35e5f978047552e1f763ec5e7fb5384))
- **mail:** Make mail readiness independent of startup validation by [@njbrake](https://github.com/njbrake) ([`8db9ef3`](https://github.com/mozilla-ai/otari/commit/8db9ef3a14d0ef1665500610a01f42cab04e7c02))
- **mail:** Use the right article for the role in an invitation by [@njbrake](https://github.com/njbrake) ([`3472d64`](https://github.com/mozilla-ai/otari/commit/3472d6498da989cc3c38e14c1227a30cbc7ce221))
- **mail:** Sanitize the envelope addresses, and work the review findings by [@njbrake](https://github.com/njbrake) ([`cdea86c`](https://github.com/mozilla-ai/otari/commit/cdea86c1efdbe93b8045cafcd839fef4e304d9c8))
- **pricing:** Map the override write race to 409, and agree on the canonical key in [#677](https://github.com/mozilla-ai/otari/pull/677) by [@khaledosman](https://github.com/khaledosman) ([`f84f3fa`](https://github.com/mozilla-ai/otari/commit/f84f3fa51705c4dd484d098d5a32c1ee014523e5))
- **auth:** Match a held address by casing, and revoke a deactivated identity's sessions in [#701](https://github.com/mozilla-ai/otari/pull/701) by [@khaledosman](https://github.com/khaledosman) ([`97ad75f`](https://github.com/mozilla-ai/otari/commit/97ad75f67efb6c63d05dbd2e2652cd18acde88bf))
- **dashboard:** Wire the password hints to their inputs, and keep the button focusable by [@khaledosman](https://github.com/khaledosman) ([`3d760e5`](https://github.com/mozilla-ai/otari/commit/3d760e58253fdfd5831b5441654ce442ced1eef8))
- **dashboard:** Clear the saved line when the password fields are retyped by [@khaledosman](https://github.com/khaledosman) ([`b03016b`](https://github.com/mozilla-ai/otari/commit/b03016b67c4e65b9f49cd077711e6f2ac9e8bf4b))
- **dashboard:** Let a claim correct the bootstrap the whole tab reads by [@khaledosman](https://github.com/khaledosman) ([`f1f809e`](https://github.com/mozilla-ai/otari/commit/f1f809ef06a70b8748b3d9753bc7207b4ad8195e))
- **dashboard:** Open the organization rail inside the mobile drawer by [@jigjigjig](https://github.com/jigjigjig) ([`24f970d`](https://github.com/mozilla-ai/otari/commit/24f970dab5f19411647d4abcd54e4162ef6dea60))
- **dashboard:** Preserve focus across navigation breakpoints in [#712](https://github.com/mozilla-ai/otari/pull/712) by [@jigjigjig](https://github.com/jigjigjig) ([`3464a78`](https://github.com/mozilla-ai/otari/commit/3464a78c6e2bb3db7459312abbb4ca9424b24c92))
- **deps:** Cap mcp below 2.0.0, which drops streamablehttp_client in [#699](https://github.com/mozilla-ai/otari/pull/699) by [@champ18ion](https://github.com/champ18ion) ([`ca12db9`](https://github.com/mozilla-ai/otari/commit/ca12db97a6e55a95e40fad92ebe3f4342179cd29))
- **dashboard:** Login design improvements in [#733](https://github.com/mozilla-ai/otari/pull/733) by [@jigjigjig](https://github.com/jigjigjig) ([`d3cd90d`](https://github.com/mozilla-ai/otari/commit/d3cd90dc883330e56ab86235dee50241d7f6ed8f))
- **dashboard:** Stop the bulk action bar sliding in from the left in [#735](https://github.com/mozilla-ai/otari/pull/735) by [@jigjigjig](https://github.com/jigjigjig) ([`7d7eb59`](https://github.com/mozilla-ai/otari/commit/7d7eb59a0a4a4fbcc777a10f92ccb23fada25855))
- **auth:** Gate master-key sign-in on the operator's password, not on any in [#746](https://github.com/mozilla-ai/otari/pull/746) by [@njbrake](https://github.com/njbrake) ([`2c06b78`](https://github.com/mozilla-ai/otari/commit/2c06b78b8d95e3cabc00eb51e62dddfbd0a068bd))
- **auth:** Lock the identity row before redeeming a verify or reset token in [#729](https://github.com/mozilla-ai/otari/pull/729) by [@AmirF194](https://github.com/AmirF194) ([`0dfb88d`](https://github.com/mozilla-ai/otari/commit/0dfb88d7e07454dcc411a7841cc1ec1590b29eaf))
- **usage:** Reserve the otari-ai: source prefix in external-usage ingest in [#772](https://github.com/mozilla-ai/otari/pull/772) by [@khaledosman](https://github.com/khaledosman) ([`38efb1f`](https://github.com/mozilla-ai/otari/commit/38efb1fac45f8de72104c21d36a014ac97c1e1a7))
- **usage:** Read a backfilled hosted row as usage this deployment served in [#773](https://github.com/mozilla-ai/otari/pull/773) by [@khaledosman](https://github.com/khaledosman) ([`cb0c62e`](https://github.com/mozilla-ai/otari/commit/cb0c62ee55444abdd54746c9d4db3a21906b9be1))
- **guardrails:** Let a mandated endpoint's failure follow its own on_unavailable setting in [#764](https://github.com/mozilla-ai/otari/pull/764) by [@njbrake](https://github.com/njbrake) ([`5a9c152`](https://github.com/mozilla-ai/otari/commit/5a9c152f4b5a7bddda3d4edb308d4b1981e7fb2c))
- **gateway:** Stop purpose-hint injection from corrupting list-shaped system content in [#730](https://github.com/mozilla-ai/otari/pull/730) by [@shoemoney](https://github.com/shoemoney) ([`899a8d1`](https://github.com/mozilla-ai/otari/commit/899a8d1c1e2f1d5e171b81430e5ecab1700b05cb))
- **tools:** Address review on the sandbox image and tool-set policy by [@njbrake](https://github.com/njbrake) ([`6857615`](https://github.com/mozilla-ai/otari/commit/685761535c76f8cacbe81cc0e209e6e1eec1377d))
- **tools:** Make the storable tool rule and the admission rule one rule by [@njbrake](https://github.com/njbrake) ([`3b705d5`](https://github.com/mozilla-ai/otari/commit/3b705d5077ce75959a3872427d42bb1f2e30e65f))
- **dashboard:** Keep a stale tool policy the deployment is refusing by [@njbrake](https://github.com/njbrake) ([`1e603eb`](https://github.com/mozilla-ai/otari/commit/1e603eb72a6cfb81a7ba20de6cce2f12a029bfc2))
- **migrations:** Re-point onto main's head after the usage-provenance migration in [#766](https://github.com/mozilla-ai/otari/pull/766) by [@njbrake](https://github.com/njbrake) ([`111f62c`](https://github.com/mozilla-ai/otari/commit/111f62c057f1d045bd53512fd34901cd9faf93a9))
- **dashboard:** Stop the pricing alarm from pushing the shell down in [#778](https://github.com/mozilla-ai/otari/pull/778) by [@jigjigjig](https://github.com/jigjigjig) ([`e2f8ed4`](https://github.com/mozilla-ai/otari/commit/e2f8ed4565f92ed0c3fe4a6873d8fa7dbb1d8237))
- **dashboard:** End the create-workspace flow inside the new workspace in [#780](https://github.com/mozilla-ai/otari/pull/780) by [@jigjigjig](https://github.com/jigjigjig) ([`e3a5e8c`](https://github.com/mozilla-ai/otari/commit/e3a5e8c6ec1d4f4f02dcb7f27028670999f6372a))
- **api:** Expose prompt cache keys in [#777](https://github.com/mozilla-ai/otari/pull/777) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`1e29bbb`](https://github.com/mozilla-ai/otari/commit/1e29bbb29cc7daf548bfa2e0bcbe2b7eeb595101))
- **mcp:** Reject duplicate MCP server names before they collapse silently in [#792](https://github.com/mozilla-ai/otari/pull/792) by [@AmirF194](https://github.com/AmirF194) ([`6eade83`](https://github.com/mozilla-ai/otari/commit/6eade83784ec6170a44f84326c58bb45e4ca6b8b))
- **gateway:** Address Gateway 502s on max_completion_tokens (OpenAI's current field name) in [#769](https://github.com/mozilla-ai/otari/pull/769) by [@aittalam](https://github.com/aittalam) ([`e676ced`](https://github.com/mozilla-ai/otari/commit/e676cedee403210114bff8e18e31f4dfd35e4d67))
- **dashboard:** Repair the text-subtle contrast failure, and retune the type scale in [#807](https://github.com/mozilla-ai/otari/pull/807) by [@jigjigjig](https://github.com/jigjigjig) ([`b37d7b7`](https://github.com/mozilla-ai/otari/commit/b37d7b73b7e35b33747a174126f4e49008694ee7))
- **dashboard:** Anchor the filter dropdowns under their trigger in [#800](https://github.com/mozilla-ai/otari/pull/800) by [@jigjigjig](https://github.com/jigjigjig) ([`c070c6d`](https://github.com/mozilla-ai/otari/commit/c070c6d59a984d79d06b3b20c3c4b672cfdabfbc))
- **api:** Gate the deployment-wide management plane on operator authority in [#821](https://github.com/mozilla-ai/otari/pull/821) by [@njbrake](https://github.com/njbrake) ([`eb900b8`](https://github.com/mozilla-ai/otari/commit/eb900b85e28d7c05f49c8d8a75f82adf1949f0a4))
- **dashboard:** Point hosted request snippets at the data-plane gateway in [#825](https://github.com/mozilla-ai/otari/pull/825) by [@njbrake](https://github.com/njbrake) ([`8d225d0`](https://github.com/mozilla-ai/otari/commit/8d225d076c013c07863f2fa1f8cb7cefb378abbb))
- **api:** Give hosted mode a management-only posture in [#824](https://github.com/mozilla-ai/otari/pull/824) by [@njbrake](https://github.com/njbrake) ([`b4ed34f`](https://github.com/mozilla-ai/otari/commit/b4ed34ff9a245400fca890fe9134d9013be00584))
- **config:** Refuse a data_plane_url that already names /v1 in [#828](https://github.com/mozilla-ai/otari/pull/828) by [@njbrake](https://github.com/njbrake) ([`1d7bd27`](https://github.com/mozilla-ai/otari/commit/1d7bd27ea68e35a9de4e1d0a760bb6cdd35814cb))
- **api:** Answer a HEAD probe from the mode stub routers in [#831](https://github.com/mozilla-ai/otari/pull/831) by [@khaledosman](https://github.com/khaledosman) ([`6ddc8f8`](https://github.com/mozilla-ai/otari/commit/6ddc8f8646350ce398a966f4907352eeff0054cf))
- **dashboard:** Hand an accepted invitation off to the claim form in [#841](https://github.com/mozilla-ai/otari/pull/841) by [@njbrake](https://github.com/njbrake) ([`fb391e8`](https://github.com/mozilla-ai/otari/commit/fb391e8871dd035c6d59d05b6577ec18278d2585))
- **dashboard:** Take the sidebar's operator answer off the membership context in [#852](https://github.com/mozilla-ai/otari/pull/852) by [@khaledosman](https://github.com/khaledosman) ([`ae2910e`](https://github.com/mozilla-ai/otari/commit/ae2910e1eada058ba5274809524f7db1f312b9ee))
- **dashboard:** Report provider-key encryption on a tenant-readable contract in [#851](https://github.com/mozilla-ai/otari/pull/851) by [@khaledosman](https://github.com/khaledosman) ([`140292b`](https://github.com/mozilla-ai/otari/commit/140292b4fa240ea1b0044287627ce2fa0c16ed86))
- **dashboard:** Serve the Tools pages to non-operators in [#864](https://github.com/mozilla-ai/otari/pull/864) by [@khaledosman](https://github.com/khaledosman) ([`b00696b`](https://github.com/mozilla-ai/otari/commit/b00696b5b6b83cf41605932bd06e4012ef7d5bda))
- **dashboard:** Withhold operator-only budget reads from the workspaces page in [#862](https://github.com/mozilla-ai/otari/pull/862) by [@khaledosman](https://github.com/khaledosman) ([`01b0d28`](https://github.com/mozilla-ai/otari/commit/01b0d28d4e9493bab8aa1f2d722c9c71e395b590))
- **dashboard:** Land every signed-in caller on a usage overview in [#863](https://github.com/mozilla-ai/otari/pull/863) by [@khaledosman](https://github.com/khaledosman) ([`fec213c`](https://github.com/mozilla-ai/otari/commit/fec213c98ddd5729a5b6f89bc0448d9c927ba610))
- **dashboard:** Put the last six bare headings on the type scale in [#865](https://github.com/mozilla-ai/otari/pull/865) by [@khaledosman](https://github.com/khaledosman) ([`4f96eff`](https://github.com/mozilla-ai/otari/commit/4f96eff1fb1637617c091c3c6ba90407c95edf60))
- **dashboard:** Name the person at the foot of the sidebar, not their role in [#869](https://github.com/mozilla-ai/otari/pull/869) by [@njbrake](https://github.com/njbrake) ([`6f7cf23`](https://github.com/mozilla-ai/otari/commit/6f7cf23bf7a628a5c2c54eceffefc009e972b317))
- **dashboard:** Generate the PWA manifest from the build's base path in [#858](https://github.com/mozilla-ai/otari/pull/858) by [@khaledosman](https://github.com/khaledosman) ([`e6dd017`](https://github.com/mozilla-ai/otari/commit/e6dd017f9a04b55bb4a0f602a8e724099724a4c1))
- **tenancy:** Gate the org provider-keys list on organization management in [#873](https://github.com/mozilla-ai/otari/pull/873) by [@khaledosman](https://github.com/khaledosman) ([`7aa952f`](https://github.com/mozilla-ai/otari/commit/7aa952f473bb4a240761d1cb817b5be35edd5b5e))
- **dashboard:** Open Model pricing to organization admins in [#872](https://github.com/mozilla-ai/otari/pull/872) by [@njbrake](https://github.com/njbrake) ([`9b0760c`](https://github.com/mozilla-ai/otari/commit/9b0760c46df75ed0ecac3f07161d6d871a80a06c))
- **dashboard:** Clear the accessibility debt in the key reveal, confirms, type scale and touch targets in [#890](https://github.com/mozilla-ai/otari/pull/890) by [@khaledosman](https://github.com/khaledosman) ([`b40c33e`](https://github.com/mozilla-ai/otari/commit/b40c33e33523fdda0f1c1a9e5c4835bfc8fefe11))
- **hybrid:** Map PLATFORM_HEALTH_PATH and trust only a 2xx from the platform probe in [#888](https://github.com/mozilla-ai/otari/pull/888) by [@njbrake](https://github.com/njbrake) ([`61a670e`](https://github.com/mozilla-ai/otari/commit/61a670e9eab9f15dd678153ae3ded4c287e55d63))
- **dashboard:** Decide the Overview's variant from the organization context in [#894](https://github.com/mozilla-ai/otari/pull/894) by [@khaledosman](https://github.com/khaledosman) ([`6c6f204`](https://github.com/mozilla-ai/otari/commit/6c6f2045e617e6c51bc07ba575566593d23262cf))
- **api:** Gate the deployment-wide routers on the router, not per route in [#895](https://github.com/mozilla-ai/otari/pull/895) by [@khaledosman](https://github.com/khaledosman) ([`d38a633`](https://github.com/mozilla-ai/otari/commit/d38a6333a67632c027a6236589d2c11fdf702ec2))
- **api:** Refuse to cap a gateway user at an organization's budget in [#898](https://github.com/mozilla-ai/otari/pull/898) by [@khaledosman](https://github.com/khaledosman) ([`60a5d8c`](https://github.com/mozilla-ai/otari/commit/60a5d8c07a11f93e362e59247f04e352816a0eac))
- **db:** Hand the request's connection back before the provider call in [#911](https://github.com/mozilla-ai/otari/pull/911) by [@njbrake](https://github.com/njbrake) ([`925e115`](https://github.com/mozilla-ai/otari/commit/925e115bfa321add9a46a5d3c4f6b76ac0908f35))
- **migrations:** Run otari's chain only against otari's own database in [#919](https://github.com/mozilla-ai/otari/pull/919) by [@khaledosman](https://github.com/khaledosman) ([`5018b64`](https://github.com/mozilla-ai/otari/commit/5018b6465269ffa72d71ef7590acbc5fc7cc5598))
- **api:** Refuse a blank provider narrowing on POST /v1/scoped-budgets in [#912](https://github.com/mozilla-ai/otari/pull/912) by [@champ18ion](https://github.com/champ18ion) ([`4d767d1`](https://github.com/mozilla-ai/otari/commit/4d767d1e3dc720253d9070c97911569a6944d62c))
- **messages:** Preserve Anthropic container field in [#916](https://github.com/mozilla-ai/otari/pull/916) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`1ca6ac4`](https://github.com/mozilla-ai/otari/commit/1ca6ac4951decdbbd5f2eced5227d36981e0bb7b))
- **usage:** Scope /v1/usage/count to imported rows for the select-all affordance in [#840](https://github.com/mozilla-ai/otari/pull/840) by [@AloysJehwin](https://github.com/AloysJehwin) ([`3a8500b`](https://github.com/mozilla-ai/otari/commit/3a8500b241c458d3617cc214b41fb768972d6ef4))
- **messages:** Adopt any-llm container support in [#938](https://github.com/mozilla-ai/otari/pull/938) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`70e3544`](https://github.com/mozilla-ai/otari/commit/70e35441c13141d9ea905e16afa0d4543786c3d0))
- **streaming:** Relax final forwarded-tool timeout in [#827](https://github.com/mozilla-ai/otari/pull/827) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`0edd6ab`](https://github.com/mozilla-ai/otari/commit/0edd6ab62fd1979d1774c4fd6eccb5d9d903e82b))
- **mcp:** Stop managed transport redirects in [#948](https://github.com/mozilla-ai/otari/pull/948) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`d894843`](https://github.com/mozilla-ai/otari/commit/d894843f72bc2b24c57575d80caa32d03572950c))
- **dashboard:** Correct two sidebar defects and inline the record copy control in [#956](https://github.com/mozilla-ai/otari/pull/956) by [@jigjigjig](https://github.com/jigjigjig) ([`4bf2a88`](https://github.com/mozilla-ai/otari/commit/4bf2a888b8df8dc9868f0dd259e4b7595969d187))
- **files:** Document binary download responses in [#949](https://github.com/mozilla-ai/otari/pull/949) by [@Ovvomii](https://github.com/Ovvomii) ([`d5d355b`](https://github.com/mozilla-ai/otari/commit/d5d355b39d168d3578efe08759e3073baf1f0672))


### Features

- **files:** Add S3-compatible object storage backend in [#411](https://github.com/mozilla-ai/otari/pull/411) by [@champ18ion](https://github.com/champ18ion) ([`3f4f8dc`](https://github.com/mozilla-ai/otari/commit/3f4f8dcea6f3c7a6f69fbe652676e058c4710965))
- **dashboard:** Bundle the operator user guide and serve it at /#/docs in [#434](https://github.com/mozilla-ai/otari/pull/434) by [@njbrake](https://github.com/njbrake) ([`8d1c1e9`](https://github.com/mozilla-ai/otari/commit/8d1c1e9f6910733e2b0ad6b3250912cf92244640))
- **auth:** Rate-limit dashboard sign-in against brute-force attempts in [#437](https://github.com/mozilla-ai/otari/pull/437) by [@champ18ion](https://github.com/champ18ion) ([`2657bc9`](https://github.com/mozilla-ai/otari/commit/2657bc94f9afe8c209aee7ca20cad7147823f123))
- **providers:** Add opt-in SSRF gate for provider api_base in [#441](https://github.com/mozilla-ai/otari/pull/441) by [@njbrake](https://github.com/njbrake) ([`a660931`](https://github.com/mozilla-ai/otari/commit/a660931cde009af4df6f2c9399c3df2cac0d3812))
- **web-search:** Support recency filtering and publish dates in Brave adapter in [#442](https://github.com/mozilla-ai/otari/pull/442) by [@champ18ion](https://github.com/champ18ion) ([`09fe531`](https://github.com/mozilla-ai/otari/commit/09fe531c817c700c1eab07b5cda64ad3b2ce3bb4))
- **dashboard:** Make the activity histogram the time-range selector in [#445](https://github.com/mozilla-ai/otari/pull/445) by [@njbrake](https://github.com/njbrake) ([`ffad6b5`](https://github.com/mozilla-ai/otari/commit/ffad6b57537d85ae756de29c86492eeaddf4dc13))
- **dashboard:** Install the dashboard to a home screen with the Otari icon in [#450](https://github.com/mozilla-ai/otari/pull/450) by [@njbrake](https://github.com/njbrake) ([`e646444`](https://github.com/mozilla-ai/otari/commit/e646444c8986abb2f27c54d96a28dcf9d5d958a7))
- **aliases:** Scope a model alias to a single user in [#455](https://github.com/mozilla-ai/otari/pull/455) by [@njbrake](https://github.com/njbrake) ([`dbbfebc`](https://github.com/mozilla-ai/otari/commit/dbbfebc19e76ee3878987025989c9437680333ea))
- **dashboard:** Surface failing requests so admins see dropped traffic in [#449](https://github.com/mozilla-ai/otari/pull/449) by [@njbrake](https://github.com/njbrake) ([`0b37186`](https://github.com/mozilla-ai/otari/commit/0b3718617a31738aa04763c54b7961af712fe9e7))
- **lint:** Enforce gateway layer rules via check_architecture.py in [#475](https://github.com/mozilla-ai/otari/pull/475) by [@peteski22](https://github.com/peteski22) ([`f348d60`](https://github.com/mozilla-ai/otari/commit/f348d606ace216b1f114685b8ac5fd0ec8859f4d))
- **observability:** Log the remaining gateway-side rejections in [#472](https://github.com/mozilla-ai/otari/pull/472) by [@njbrake](https://github.com/njbrake) ([`1a55d9f`](https://github.com/mozilla-ai/otari/commit/1a55d9f019eb383d4a035ad520436506ddcc9c7b))
- **usage:** Break spend down by session, endpoint, and provider in [#469](https://github.com/mozilla-ai/otari/pull/469) by [@njbrake](https://github.com/njbrake) ([`9d1b3e6`](https://github.com/mozilla-ai/otari/commit/9d1b3e6ec244f7b039863cde9b7073e0d166bb12))
- **search:** Add a billed POST /v1/search pass-through in [#473](https://github.com/mozilla-ai/otari/pull/473) by [@njbrake](https://github.com/njbrake) ([`0e508d9`](https://github.com/mozilla-ai/otari/commit/0e508d95c69cef63d5406aabc3be78e2072a8b92))
- **usage:** Record a status code on usage logs so failures can be classified in [#470](https://github.com/mozilla-ai/otari/pull/470) by [@njbrake](https://github.com/njbrake) ([`86e5353`](https://github.com/mozilla-ai/otari/commit/86e5353713b24bbce47f13f153539dc8c02eac1d))
- **dashboard:** Browsable activity log and rebuilt usage analytics in [#474](https://github.com/mozilla-ai/otari/pull/474) by [@njbrake](https://github.com/njbrake) ([`86bf391`](https://github.com/mozilla-ai/otari/commit/86bf3915b71381ea0cbf740617ef186784a92925))
- **dashboard:** Show the failure diagnostic and status code in the activity detail in [#482](https://github.com/mozilla-ai/otari/pull/482) by [@njbrake](https://github.com/njbrake) ([`8c35a87`](https://github.com/mozilla-ai/otari/commit/8c35a875382d1d0bd39c47c9a6445c4a8b03f4c7))
- **dashboard:** Make ids selectable and copyable in the tables in [#485](https://github.com/mozilla-ai/otari/pull/485) by [@njbrake](https://github.com/njbrake) ([`9f436e2`](https://github.com/mozilla-ai/otari/commit/9f436e2b70d0abc48ede55f2b6a4e684907c495b))
- **dashboard:** Price a model the catalogue does not list in [#490](https://github.com/mozilla-ai/otari/pull/490) by [@njbrake](https://github.com/njbrake) ([`4795754`](https://github.com/mozilla-ai/otari/commit/4795754813eaa86140a4d89187e40a6cfb0fe3f0))
- **routing:** Named routing policies with failover, budget tier-down, and enforced guardrails in [#492](https://github.com/mozilla-ai/otari/pull/492) by [@njbrake](https://github.com/njbrake) ([`e4ed919`](https://github.com/mozilla-ai/otari/commit/e4ed919922b312942af2ea2bde792489c04c853e))
- **hybrid:** Forward provider-specific extra_params through resolved attempts in [#496](https://github.com/mozilla-ai/otari/pull/496) by [@tbille](https://github.com/tbille) ([`0d78ff6`](https://github.com/mozilla-ai/otari/commit/0d78ff65effa7f33dfd50e3618ca25dbf53c9c8c))
- **tools:** Meter and bill gateway-run tool calls in [#504](https://github.com/mozilla-ai/otari/pull/504) by [@njbrake](https://github.com/njbrake) ([`d71a9ce`](https://github.com/mozilla-ai/otari/commit/d71a9cecab998398361f03ce5f96a1cb48149cd7))
- **dashboard:** Show what served a routed request in the activity log by [@njbrake](https://github.com/njbrake) ([`dbf6a51`](https://github.com/mozilla-ai/otari/commit/dbf6a51102ff821508c91583f4f07ce2fc951fd2))
- **messages:** Support Anthropic context compaction in [#512](https://github.com/mozilla-ai/otari/pull/512) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`726eb63`](https://github.com/mozilla-ai/otari/commit/726eb63714a0326101fb8f56709216296fca1e3f))
- **keys:** Add per-key ignore_user_mismatch opt-out in [#510](https://github.com/mozilla-ai/otari/pull/510) by [@njbrake](https://github.com/njbrake) ([`19266bd`](https://github.com/mozilla-ai/otari/commit/19266bdd3890b350338c7a0b51a2735636b206a2))
- **dashboard:** Edit provider client_args from the Providers page in [#520](https://github.com/mozilla-ai/otari/pull/520) by [@njbrake](https://github.com/njbrake) ([`d036f1b`](https://github.com/mozilla-ai/otari/commit/d036f1bb193c2d1c5672896037efdd1e52a041fb))
- **dashboard:** Filter usage views on several models, users, or keys in [#521](https://github.com/mozilla-ai/otari/pull/521) by [@njbrake](https://github.com/njbrake) ([`9ef21b1`](https://github.com/mozilla-ai/otari/commit/9ef21b1fb1cb9f8b995347ba785be0549e0e589c))
- **tools:** Accept natural web_search tool declarations and emit native result blocks in [#523](https://github.com/mozilla-ai/otari/pull/523) by [@njbrake](https://github.com/njbrake) ([`611fd62`](https://github.com/mozilla-ai/otari/commit/611fd62e6cc251f0a85a907190b868f5ef500ce4))
- **sdk-codegen:** Queue auto-merge on the regeneration PR in [#519](https://github.com/mozilla-ai/otari/pull/519) by [@njbrake](https://github.com/njbrake) ([`197fb33`](https://github.com/mozilla-ai/otari/commit/197fb338190eed9edb40faf6d9124c169cdb6d01))
- **streaming:** Send SSE keepalives while a provider stream is idle in [#528](https://github.com/mozilla-ai/otari/pull/528) by [@njbrake](https://github.com/njbrake) ([`d6d686b`](https://github.com/mozilla-ai/otari/commit/d6d686b229cb105b648f84edad7072f3a11e5922))
- **router:** Learned kNN router as a routing-policy backend in [#188](https://github.com/mozilla-ai/otari/pull/188) by [@njbrake](https://github.com/njbrake) ([`8b20687`](https://github.com/mozilla-ai/otari/commit/8b20687b89ab4cf0e33cddad3c7b69beefd0cdde))
- **responses:** Preserve context compaction through tool loops in [#513](https://github.com/mozilla-ai/otari/pull/513) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`1d8af00`](https://github.com/mozilla-ai/otari/commit/1d8af000f2e4736655dbabb31590568b11bc60cc))
- **code-execution:** Publish the wire contract and type the sandbox client in [#544](https://github.com/mozilla-ai/otari/pull/544) by [@khaledosman](https://github.com/khaledosman) ([`8b7e1d7`](https://github.com/mozilla-ai/otari/commit/8b7e1d72467d5503db7cbd603a422884775ab97f))
- **dashboard:** Show requests in flight on the activity page in [#549](https://github.com/mozilla-ai/otari/pull/549) by [@njbrake](https://github.com/njbrake) ([`4600ae4`](https://github.com/mozilla-ai/otari/commit/4600ae4b21b3421db3ab4bf106d4880fe13eccb0))
- **routing:** Weighted policy for load balancing across providers in [#553](https://github.com/mozilla-ai/otari/pull/553) by [@njbrake](https://github.com/njbrake) ([`709c794`](https://github.com/mozilla-ai/otari/commit/709c7947ebb25f1efde1c8eec55124fe3a639586))
- **dashboard:** Share the usage view as an image in [#555](https://github.com/mozilla-ai/otari/pull/555) by [@njbrake](https://github.com/njbrake) ([`d864e05`](https://github.com/mozilla-ai/otari/commit/d864e05edeee8a467384667f922a59470458c504))
- **otlp:** Capture coding-agent behavioral events into agent_telemetry in [#548](https://github.com/mozilla-ai/otari/pull/548) by [@arthuursantos](https://github.com/arthuursantos) ([`7bd6546`](https://github.com/mozilla-ai/otari/commit/7bd6546794bf47f82bbaefe39e7c633e0950bc29))
- **routing:** Rename policies in place, and stop them hiding candidate prices in [#560](https://github.com/mozilla-ai/otari/pull/560) by [@pss-julien](https://github.com/pss-julien) ([`e0db77d`](https://github.com/mozilla-ai/otari/commit/e0db77d272fdf5a60aa0cdfcbca0a74ee184cd9d))
- **telemetry:** Receive OTLP outcome metrics and read them per unit of spend in [#567](https://github.com/mozilla-ai/otari/pull/567) by [@arthuursantos](https://github.com/arthuursantos) ([`4a95bb5`](https://github.com/mozilla-ai/otari/commit/4a95bb53079ea9ca9a748ed8935bab4e7a42653b))
- **dashboard:** Stop the activity log refreshing itself in [#569](https://github.com/mozilla-ai/otari/pull/569) by [@njbrake](https://github.com/njbrake) ([`f32436c`](https://github.com/mozilla-ai/otari/commit/f32436cacc8441ee429b69daa61b7fb3d23b238f))
- **search:** Serve POST /v1/search from a SearXNG backend in [#598](https://github.com/mozilla-ai/otari/pull/598) by [@njbrake](https://github.com/njbrake) ([`8eca8f5`](https://github.com/mozilla-ai/otari/commit/8eca8f5fb2674d7e76f8e0c65c347271ec92160e))
- **code-execution:** Publish the OpenAPI IDL and a backend conformance check in [#578](https://github.com/mozilla-ai/otari/pull/578) by [@khaledosman](https://github.com/khaledosman) ([`8b9a326`](https://github.com/mozilla-ai/otari/commit/8b9a32614a78b0ffe98df3e32eafc09293bd1f6d))
- **search:** Manage search tools at runtime from the dashboard in [#604](https://github.com/mozilla-ai/otari/pull/604) by [@njbrake](https://github.com/njbrake) ([`af26c38`](https://github.com/mozilla-ai/otari/commit/af26c3842a2856d6d7a710b4e40c729d63f4a2a1))
- **scripts:** Enforce OSS/enterprise boundary in check_architecture.py in [#609](https://github.com/mozilla-ai/otari/pull/609) by [@tbille](https://github.com/tbille) ([`dfffeb3`](https://github.com/mozilla-ai/otari/commit/dfffeb326c906dcb6edce17fb8322dea7e14581c))
- **dashboard:** Select the runtime context from a deployment bootstrap in [#618](https://github.com/mozilla-ai/otari/pull/618) by [@njbrake](https://github.com/njbrake) ([`88c24ac`](https://github.com/mozilla-ai/otari/commit/88c24ac13098cf08037794c64710a13377498540))
- **dashboard:** Render the sidebar from a nav registry with an entitlement gate in [#619](https://github.com/mozilla-ai/otari/pull/619) by [@njbrake](https://github.com/njbrake) ([`492d156`](https://github.com/mozilla-ai/otari/commit/492d1562f2491baaa39ed56af6516b2235ad7931))
- **dashboard:** Rehome the shared design foundation from the platform UI in [#620](https://github.com/mozilla-ai/otari/pull/620) by [@njbrake](https://github.com/njbrake) ([`0fb1b24`](https://github.com/mozilla-ai/otari/commit/0fb1b24edef84617f12c12f1ac8996a5a4a5204a))
- **dashboard:** Rebuild every page on the shared design foundation in [#622](https://github.com/mozilla-ai/otari/pull/622) by [@njbrake](https://github.com/njbrake) ([`df9d01a`](https://github.com/mozilla-ai/otari/commit/df9d01a6967634f824e14be08303f3c164936299))
- **dashboard:** Boot a hybrid gateway into a data-plane landing page in [#623](https://github.com/mozilla-ai/otari/pull/623) by [@njbrake](https://github.com/njbrake) ([`7797e83`](https://github.com/mozilla-ai/otari/commit/7797e83c33b8421e72bce996cc10f95d69045eed))
- **hybrid:** Read the platform's optional caller-identity field in [#615](https://github.com/mozilla-ai/otari/pull/615) by [@tbille](https://github.com/tbille) ([`ad3efac`](https://github.com/mozilla-ai/otari/commit/ad3efacddc447f37bca061f99cfbc0bff98e7cce))
- **reprise:** Retain the resolved workspace and organization ids in [#628](https://github.com/mozilla-ai/otari/pull/628) by [@dpoulopoulos](https://github.com/dpoulopoulos) ([`bfaccef`](https://github.com/mozilla-ai/otari/commit/bfaccef83d94e55f32b2ac483be708e76ec09c4e))
- **tenancy:** Land the reconciled tenancy schema on an async repository base in [#624](https://github.com/mozilla-ai/otari/pull/624) by [@njbrake](https://github.com/njbrake) ([`3ef8ac8`](https://github.com/mozilla-ai/otari/commit/3ef8ac87d7adc3132d63645f79383289a43fbe69))
- **tenancy:** Serve organizations, workspaces, and memberships in [#625](https://github.com/mozilla-ai/otari/pull/625) by [@njbrake](https://github.com/njbrake) ([`9a32cc0`](https://github.com/mozilla-ai/otari/commit/9a32cc06143622bf8f643a75774272c2155ec21b))
- **tenancy:** Give the tenancy model a request plane in [#633](https://github.com/mozilla-ai/otari/pull/633) by [@njbrake](https://github.com/njbrake) ([`5d5ebff`](https://github.com/mozilla-ai/otari/commit/5d5ebffb3f2a9aac3f25da17b1c7285de14f1d8a))
- **dashboard:** Port the tenancy pages onto the rehomed control plane in [#626](https://github.com/mozilla-ai/otari/pull/626) by [@njbrake](https://github.com/njbrake) ([`4812bcf`](https://github.com/mozilla-ai/otari/commit/4812bcf472bfed8ed73e19dd9675e38aa0638aba))
- **tenancy:** Add the nullable credential columns to `user` in [#667](https://github.com/mozilla-ai/otari/pull/667) by [@njbrake](https://github.com/njbrake) ([`c9891ef`](https://github.com/mozilla-ai/otari/commit/c9891ef5fad0e81ccdd016ee7f6bda749b3f95af))
- **dashboard:** Port the nav label-override seam in [#664](https://github.com/mozilla-ai/otari/pull/664) by [@njbrake](https://github.com/njbrake) ([`b4c5861`](https://github.com/mozilla-ai/otari/commit/b4c5861fb3a273f59dcb276e97f88638c1d28359))
- **budgets:** Let a scoped budget reset on a UTC calendar boundary in [#640](https://github.com/mozilla-ai/otari/pull/640) by [@njbrake](https://github.com/njbrake) ([`d37fe93`](https://github.com/mozilla-ai/otari/commit/d37fe9333773b6c7e00be208b3b0da7a6341cfdf))
- **dashboard:** Bring the navigation shell onto the design in [#638](https://github.com/mozilla-ai/otari/pull/638) by [@jigjigjig](https://github.com/jigjigjig) ([`94ed29c`](https://github.com/mozilla-ai/otari/commit/94ed29c8bb10a66b01ee42b919c7e6e595ed83a8))
- **platform:** Return settled cost inline in [#675](https://github.com/mozilla-ai/otari/pull/675) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`169a1b4`](https://github.com/mozilla-ai/otari/commit/169a1b4987e062612af1a7edcbf458d959cb1a31))
- **pricing:** Per-organization model rate overrides in [#674](https://github.com/mozilla-ai/otari/pull/674) by [@khaledosman](https://github.com/khaledosman) ([`244bec5`](https://github.com/mozilla-ai/otari/commit/244bec565b3538ea597c6a5d0a1865b8387bb48b))
- **tenancy:** Invitations for organization and workspace membership in [#668](https://github.com/mozilla-ai/otari/pull/668) by [@tbille](https://github.com/tbille) ([`dbc3c69`](https://github.com/mozilla-ai/otari/commit/dbc3c69371817275f14752a5cfc98f0e771d7308))
- **dashboard:** Give dashboard sessions a user identity in [#681](https://github.com/mozilla-ai/otari/pull/681) by [@njbrake](https://github.com/njbrake) ([`80f4074`](https://github.com/mozilla-ai/otari/commit/80f40743d0384ffb4c12e801f74c793d43def266))
- **tenancy:** Workspace per-member budget defaults in [#671](https://github.com/mozilla-ai/otari/pull/671) by [@tbille](https://github.com/tbille) ([`4407789`](https://github.com/mozilla-ai/otari/commit/4407789772fdf01e5411ef20cd50b144d55d4252))
- **provider-keys:** Add organization-scoped BYO provider keys in [#670](https://github.com/mozilla-ai/otari/pull/670) by [@tbille](https://github.com/tbille) ([`a82cd29`](https://github.com/mozilla-ai/otari/commit/a82cd29356147b2c8a789f61083333a83708f0b5))
- **mail:** Make outgoing mail a transport with an honest no-transport mode by [@njbrake](https://github.com/njbrake) ([`51a6787`](https://github.com/mozilla-ai/otari/commit/51a67873fc2adb8a1a70297631378e069ec3697f))
- **auth:** Password sign-in, and the master key retires as the dashboard login in [#684](https://github.com/mozilla-ai/otari/pull/684) by [@njbrake](https://github.com/njbrake) ([`015a8ee`](https://github.com/mozilla-ai/otari/commit/015a8eefd75d888cfaa5cb760d575e683deaccea))
- **dashboard:** Give the dashboard password a page, and open the account menu's row by [@khaledosman](https://github.com/khaledosman) ([`4b9fef7`](https://github.com/mozilla-ai/otari/commit/4b9fef75c0a8a2135acfcd19c9f374d2ab02b1cc))
- **activation:** Guide a new workspace to its first successful request in [#705](https://github.com/mozilla-ai/otari/pull/705) by [@khaledosman](https://github.com/khaledosman) ([`c2dfa30`](https://github.com/mozilla-ai/otari/commit/c2dfa30691b7d50662a017020300cd75756abe4d))
- **auth:** Signup, email verification, and password reset in [#708](https://github.com/mozilla-ai/otari/pull/708) by [@tbille](https://github.com/tbille) ([`754f830`](https://github.com/mozilla-ai/otari/commit/754f830a805e80bce398e74a1746f37e67bc7df1))
- **dashboard:** One budgets page, and a person is a member in [#711](https://github.com/mozilla-ai/otari/pull/711) by [@njbrake](https://github.com/njbrake) ([`40e9c90`](https://github.com/mozilla-ai/otari/commit/40e9c90865cdeed55e7f5c7b854bdd07b7fcdc29))
- **dashboard:** Give signup, verification, and password reset their pages in [#726](https://github.com/mozilla-ai/otari/pull/726) by [@njbrake](https://github.com/njbrake) ([`34741ae`](https://github.com/mozilla-ai/otari/commit/34741ae9dd4fa133d9591dbe62fd7ee63cb9c930))
- **budgets:** Make the spend ledger exact, like the settled rows feeding it in [#722](https://github.com/mozilla-ai/otari/pull/722) by [@njbrake](https://github.com/njbrake) ([`d2ba90e`](https://github.com/mozilla-ai/otari/commit/d2ba90ea2d9d284331ff195a66318b57c621656b))
- **usage:** Record the cached-token convention on usage_logs in [#723](https://github.com/mozilla-ai/otari/pull/723) by [@njbrake](https://github.com/njbrake) ([`d80beab`](https://github.com/mozilla-ai/otari/commit/d80beabcbcf3c5f729c3ec31087f27b6bb5a9a05))
- **mcp:** Let a workspace configure its own MCP servers in [#724](https://github.com/mozilla-ai/otari/pull/724) by [@njbrake](https://github.com/njbrake) ([`a54acfe`](https://github.com/mozilla-ai/otari/commit/a54acfeadc78a83daea710fddb1c784f0776dbef))
- **gateway:** Give a workspace a code-execution policy over the deployment sandbox in [#725](https://github.com/mozilla-ai/otari/pull/725) by [@njbrake](https://github.com/njbrake) ([`0e2634c`](https://github.com/mozilla-ai/otari/commit/0e2634c37d278bdb4a85645a492ef559d93ed2e5))
- **budgets:** Close the last two gaps in workspace budget defaults in [#745](https://github.com/mozilla-ai/otari/pull/745) by [@njbrake](https://github.com/njbrake) ([`86fff80`](https://github.com/mozilla-ai/otari/commit/86fff80769478cffd61563fe20f588af66d5001b))
- **dashboard:** Add the intra-page slot seam for the top bar's balance in [#748](https://github.com/mozilla-ai/otari/pull/748) by [@njbrake](https://github.com/njbrake) ([`27c0a84`](https://github.com/mozilla-ai/otari/commit/27c0a84a69512630ce70909ce3ce8648f53862fa))
- **gateway:** Freeze dashboard sign-ins with a maintenance-mode switch in [#749](https://github.com/mozilla-ai/otari/pull/749) by [@njbrake](https://github.com/njbrake) ([`4cb3a34`](https://github.com/mozilla-ai/otari/commit/4cb3a342a35013b4c2d2ead926de1eddefae8fef))
- **gateway:** Let a workspace configure its own web search in [#744](https://github.com/mozilla-ai/otari/pull/744) by [@njbrake](https://github.com/njbrake) ([`62a25c7`](https://github.com/mozilla-ai/otari/commit/62a25c70472b3b73049a934c8c790608cb492e54))
- **dashboard:** Add a no-op telemetry seam an overlay build can replace in [#754](https://github.com/mozilla-ai/otari/pull/754) by [@njbrake](https://github.com/njbrake) ([`c3a0343`](https://github.com/mozilla-ai/otari/commit/c3a0343500ecd751c29f32a7e71b04ece744868e))
- **architecture:** Land the ports package, composition container, and bootstrap hook in [#756](https://github.com/mozilla-ai/otari/pull/756) by [@njbrake](https://github.com/njbrake) ([`150c492`](https://github.com/mozilla-ai/otari/commit/150c4929cc2267643df4700e05d9eb7e992eaef3))
- Register and sign in with passkeys in [#751](https://github.com/mozilla-ai/otari/pull/751) by [@khaledosman](https://github.com/khaledosman) ([`cf3de46`](https://github.com/mozilla-ai/otari/commit/cf3de46760db2ba4bb5403ddcd5a36cb22f734f7))
- **guardrails:** Let an organization mandate guardrails over its workspaces in [#752](https://github.com/mozilla-ai/otari/pull/752) by [@njbrake](https://github.com/njbrake) ([`698be2b`](https://github.com/mozilla-ai/otari/commit/698be2bde6d003d97d6ed566a1d704db49233b59))
- **architecture:** Resolve captured telemetry through a storage port in [#770](https://github.com/mozilla-ai/otari/pull/770) by [@khaledosman](https://github.com/khaledosman) ([`c68f3cd`](https://github.com/mozilla-ai/otari/commit/c68f3cd18c1181c0bfc607272d74a957b18b66e7))
- **dashboard:** Let a deployment point the Documentation links at its own docs site in [#774](https://github.com/mozilla-ai/otari/pull/774) by [@khaledosman](https://github.com/khaledosman) ([`ab25543`](https://github.com/mozilla-ai/otari/commit/ab255433065a71a5581ddef87b78432a1f8968d8))
- **usage:** Add pricing-provenance columns to usage_logs in [#775](https://github.com/mozilla-ai/otari/pull/775) by [@khaledosman](https://github.com/khaledosman) ([`c0f1fc6`](https://github.com/mozilla-ai/otari/commit/c0f1fc69be029a496639dc7cbacdd255a6259fb6))
- **tenancy:** Create an organization, and switch the active one in [#771](https://github.com/mozilla-ai/otari/pull/771) by [@khaledosman](https://github.com/khaledosman) ([`c33d68c`](https://github.com/mozilla-ai/otari/commit/c33d68c6dc0f9d445be6c37d8631800d5ce99772))
- **dashboard:** Add a seam an overlay resolves entitlements through in [#759](https://github.com/mozilla-ai/otari/pull/759) by [@njbrake](https://github.com/njbrake) ([`7f00911`](https://github.com/mozilla-ai/otari/commit/7f009110a615191cfe43fd9e6063602775deddfb))
- **gateway:** Price imported usage at organization rates in [#761](https://github.com/mozilla-ai/otari/pull/761) by [@njbrake](https://github.com/njbrake) ([`e42afdf`](https://github.com/mozilla-ai/otari/commit/e42afdfcfcb50b1382b07594cdd01bb17039b105))
- **dashboard:** Manage a workspace's MCP servers from Tools in [#760](https://github.com/mozilla-ai/otari/pull/760) by [@njbrake](https://github.com/njbrake) ([`281353e`](https://github.com/mozilla-ai/otari/commit/281353ef573afddb2dbda084ba5802607b708d89))
- **gateway:** Consult ModelProviderPort when no stored credential serves a candidate in [#762](https://github.com/mozilla-ai/otari/pull/762) by [@njbrake](https://github.com/njbrake) ([`26dda60`](https://github.com/mozilla-ai/otari/commit/26dda6028149baf26871272899678a44dbef39d6))
- **tools:** Let a workspace pin its sandbox image and exposed tool set by [@njbrake](https://github.com/njbrake) ([`c3a2335`](https://github.com/mozilla-ai/otari/commit/c3a2335dbf6f847146765076ba2d9d2eb400c2d1))
- Sign in with Google and GitHub, behind a real IdentityProviderPort in [#765](https://github.com/mozilla-ai/otari/pull/765) by [@njbrake](https://github.com/njbrake) ([`cc693e0`](https://github.com/mozilla-ai/otari/commit/cc693e0999dccf6c256cca41f38a44c4adabd06c))
- **budgets:** Give reservations a ledger in [#767](https://github.com/mozilla-ai/otari/pull/767) by [@njbrake](https://github.com/njbrake) ([`4a2ee91`](https://github.com/mozilla-ai/otari/commit/4a2ee9123c3181460f7512ddff4278c2e767d309))
- **tenancy:** Scope the gateway survivals to a workspace in [#784](https://github.com/mozilla-ai/otari/pull/784) by [@khaledosman](https://github.com/khaledosman) ([`a10d46f`](https://github.com/mozilla-ai/otari/commit/a10d46f1cd0f071f8bdfec767cef0b6e6f138359))
- **dashboard:** Give the shell a seam an overlay mounts a post-sign-in step in in [#793](https://github.com/mozilla-ai/otari/pull/793) by [@njbrake](https://github.com/njbrake) ([`124565e`](https://github.com/mozilla-ai/otari/commit/124565eacabdcdf001928259564a6688f1731dbf))
- **tenancy:** Give an operator a surface over the deployment's accounts in [#798](https://github.com/mozilla-ai/otari/pull/798) by [@njbrake](https://github.com/njbrake) ([`065fe51`](https://github.com/mozilla-ai/otari/commit/065fe5119188916683b5fbf80bb9ca94913fbff9))
- **dashboard:** Add a trend chip for period-over-period change in [#801](https://github.com/mozilla-ai/otari/pull/801) by [@jigjigjig](https://github.com/jigjigjig) ([`66b6537`](https://github.com/mozilla-ai/otari/commit/66b6537cca4667bea073e09083b6155227967aa2))
- **dashboard:** Render usage deltas as trend chips in [#815](https://github.com/mozilla-ai/otari/pull/815) by [@jigjigjig](https://github.com/jigjigjig) ([`4cd3f5c`](https://github.com/mozilla-ai/otari/commit/4cd3f5c6dde17e6a8a22a2e643564be78215e19a))
- **dashboard:** Land the organization provider-keys page and a hosted surface set in [#820](https://github.com/mozilla-ai/otari/pull/820) by [@njbrake](https://github.com/njbrake) ([`0dd3d6c`](https://github.com/mozilla-ai/otari/commit/0dd3d6c67a42e8f5bea95ab7240bfa80a253c6b0))
- **dashboard:** Finish the trend-chip migration on the overview page in [#830](https://github.com/mozilla-ai/otari/pull/830) by [@jigjigjig](https://github.com/jigjigjig) ([`240b732`](https://github.com/mozilla-ai/otari/commit/240b732dfdd98d062e9c30453021d34f37acd763))
- **api:** Give a tenant an organization-scoped read of their own usage in [#842](https://github.com/mozilla-ai/otari/pull/842) by [@njbrake](https://github.com/njbrake) ([`ec0d1c7`](https://github.com/mozilla-ai/otari/commit/ec0d1c7b9bd3caeecc8b99ca4bfccc1d86647e7f))
- **BREAKING:** **api:** Remove GET /v1/usage/summary.csv in [#854](https://github.com/mozilla-ai/otari/pull/854) by [@njbrake](https://github.com/njbrake) ([`884221d`](https://github.com/mozilla-ai/otari/commit/884221d8cb510b697521e1da0d6d0af7beea7fe8))
- **dashboard:** Give members a read-only view of the Build pages in [#867](https://github.com/mozilla-ai/otari/pull/867) by [@khaledosman](https://github.com/khaledosman) ([`b25554a`](https://github.com/mozilla-ai/otari/commit/b25554aa6a67daa88528a3aeb3350be93cf3707a))
- **dashboard:** Publish the deployment's legal page addresses in [#870](https://github.com/mozilla-ai/otari/pull/870) by [@njbrake](https://github.com/njbrake) ([`a40a1ca`](https://github.com/mozilla-ai/otari/commit/a40a1ca7f9370077f18de3e3beda5dce6af20468))
- **keys:** Let members create and manage their own API keys in [#866](https://github.com/mozilla-ai/otari/pull/866) by [@khaledosman](https://github.com/khaledosman) ([`75bbf68`](https://github.com/mozilla-ai/otari/commit/75bbf68a84bfccfdb5b78bb308fb98dfb412f60f))
- **budgets:** Give an organization its own budgets and spend ceilings in [#875](https://github.com/mozilla-ai/otari/pull/875) by [@khaledosman](https://github.com/khaledosman) ([`aee4cca`](https://github.com/mozilla-ai/otari/commit/aee4cca97d400cdc44738ad5772215b1b64002d4))
- **growth:** Resolve GrowthSignalPort at signup and a member's first key in [#884](https://github.com/mozilla-ai/otari/pull/884) by [@njbrake](https://github.com/njbrake) ([`aa58b5a`](https://github.com/mozilla-ai/otari/commit/aa58b5ab8a34cb661dab37199c0df33ae778d66f))
- **web-search:** Call Tavily and Brave in-process, and serve them to a data plane in [#882](https://github.com/mozilla-ai/otari/pull/882) by [@njbrake](https://github.com/njbrake) ([`466284c`](https://github.com/mozilla-ai/otari/commit/466284c144a1eb6b096c05643179005ffa109ca7))
- **dashboard:** Give a member their organization's roster in [#893](https://github.com/mozilla-ai/otari/pull/893) by [@khaledosman](https://github.com/khaledosman) ([`feae11f`](https://github.com/mozilla-ai/otari/commit/feae11f840bf6c29839ed31b2e0e3aaf0aa19662))
- **dashboard:** Add an organization-wide usage page for admins in [#897](https://github.com/mozilla-ai/otari/pull/897) by [@khaledosman](https://github.com/khaledosman) ([`196519b`](https://github.com/mozilla-ai/otari/commit/196519bb9a7935fd5b6d70d0d66f00d6c201356e))
- **dashboard:** Give organization admins Edit on the Build pages in [#889](https://github.com/mozilla-ai/otari/pull/889) by [@khaledosman](https://github.com/khaledosman) ([`ea8c750`](https://github.com/mozilla-ai/otari/commit/ea8c7508aa0f4d2c6950479a852efaac6340a8ce))
- **dashboard:** Name the setup-guide step in the telemetry vocabulary in [#908](https://github.com/mozilla-ai/otari/pull/908) by [@khaledosman](https://github.com/khaledosman) ([`bddcc53`](https://github.com/mozilla-ai/otari/commit/bddcc53d0986334070d30ff6cc47a67086ac6533))
- **budgets:** Cap tokens and requests, not dollars alone in [#906](https://github.com/mozilla-ai/otari/pull/906) by [@khaledosman](https://github.com/khaledosman) ([`01bdd8b`](https://github.com/mozilla-ai/otari/commit/01bdd8b7489d51466a9213fc12082adbfe95f50c))
- **tenancy:** Give the invitee a membership inbox to list, accept and decline in [#914](https://github.com/mozilla-ai/otari/pull/914) by [@khaledosman](https://github.com/khaledosman) ([`f2d8363`](https://github.com/mozilla-ai/otari/commit/f2d836377ae7f5cee5bbb0d481de6de8ee105691))
- **tenancy:** Email-domain auto-join, claimed and proven by DNS in [#915](https://github.com/mozilla-ai/otari/pull/915) by [@khaledosman](https://github.com/khaledosman) ([`10c4e6c`](https://github.com/mozilla-ai/otari/commit/10c4e6cfcb8bf9c9c110ed171f7ca5f7a9f78c03))
- **api:** Expose managed MCP activity in Messages streams in [#795](https://github.com/mozilla-ai/otari/pull/795) by [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) ([`9930c86`](https://github.com/mozilla-ai/otari/commit/9930c865e390d3dce4e96a5b57f6e3873c648ef4))
- **dashboard:** Redesign in [#934](https://github.com/mozilla-ai/otari/pull/934) by [@jigjigjig](https://github.com/jigjigjig) ([`12e6770`](https://github.com/mozilla-ai/otari/commit/12e67707fdcbffec5f1bcb1ceea25fd511da5f77))


### Other

- Disable auto_assign_reviewers in configuration in [#551](https://github.com/mozilla-ai/otari/pull/551) by [@njbrake](https://github.com/njbrake) ([`25a9e37`](https://github.com/mozilla-ai/otari/commit/25a9e37ab072b84db1d5f598daf6d49ef5e3c244))


### Performance

- **dashboard:** Take provider dials and whole-table reads off page loads in [#535](https://github.com/mozilla-ai/otari/pull/535) by [@njbrake](https://github.com/njbrake) ([`4b63dce`](https://github.com/mozilla-ai/otari/commit/4b63dce66bccf264b1645801725ca918eade0079))



### New Contributors

- [@Ovvomii](https://github.com/Ovvomii) made their first contribution in [#949](https://github.com/mozilla-ai/otari/pull/949)
- [@jigjigjig](https://github.com/jigjigjig) made their first contribution in [#956](https://github.com/mozilla-ai/otari/pull/956)
- [@HareeshBahuleyan](https://github.com/HareeshBahuleyan) made their first contribution in [#948](https://github.com/mozilla-ai/otari/pull/948)
- [@AmirF194](https://github.com/AmirF194) made their first contribution in [#792](https://github.com/mozilla-ai/otari/pull/792)
- [@shoemoney](https://github.com/shoemoney) made their first contribution in [#730](https://github.com/mozilla-ai/otari/pull/730)
- [@dpoulopoulos](https://github.com/dpoulopoulos) made their first contribution in [#628](https://github.com/mozilla-ai/otari/pull/628)
- [@Copilot](https://github.com/Copilot) made their first contribution in [#575](https://github.com/mozilla-ai/otari/pull/575)
- [@arthuursantos](https://github.com/arthuursantos) made their first contribution in [#567](https://github.com/mozilla-ai/otari/pull/567)
- [@pss-julien](https://github.com/pss-julien) made their first contribution in [#562](https://github.com/mozilla-ai/otari/pull/562)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.4.0...v0.5.0
## [0.4.0](https://github.com/mozilla-ai/otari/releases/tag/v0.4.0) - 2026-07-24



### Bug Fixes

- **dashboard:** Align input boxes on the tools & guardrails page in [#383](https://github.com/mozilla-ai/otari/pull/383) by [@njbrake](https://github.com/njbrake) ([`fa68234`](https://github.com/mozilla-ai/otari/commit/fa682347676832ac59535e0ed95cc7d14519ff55))
- **models:** List env-credentialed providers in /v1/models in [#388](https://github.com/mozilla-ai/otari/pull/388) by [@njbrake](https://github.com/njbrake) ([`340bd4b`](https://github.com/mozilla-ai/otari/commit/340bd4bba2d68de38eda61d08086ea935e342427))
- Surface actionable tools + reasoning_effort provider error in [#385](https://github.com/mozilla-ai/otari/pull/385) by [@njbrake](https://github.com/njbrake) ([`47c142c`](https://github.com/mozilla-ai/otari/commit/47c142cfccfd7335ae91d422fa0a10ac2c6be596))
- **dashboard:** Make the provider picker open instantly (lazy split) in [#382](https://github.com/mozilla-ai/otari/pull/382) by [@njbrake](https://github.com/njbrake) ([`e16e49f`](https://github.com/mozilla-ai/otari/commit/e16e49fd6328b5b69f75b2f9bba85738e1a01b5f))
- **dashboard:** Persist sign-in with an HttpOnly session cookie in [#384](https://github.com/mozilla-ai/otari/pull/384) by [@njbrake](https://github.com/njbrake) ([`f462b03`](https://github.com/mozilla-ai/otari/commit/f462b03e2832c9ca6345a3c9e2039ca884d7e40e))
- **dashboard:** Make the dashboard mobile friendly in [#406](https://github.com/mozilla-ai/otari/pull/406) by [@njbrake](https://github.com/njbrake) ([`819681d`](https://github.com/mozilla-ai/otari/commit/819681d91c1aa7b4026e119b9a0b799014a2ed2c))
- **hybrid:** Recognize SDK-wrapped timeout/connection errors for fallback in [#381](https://github.com/mozilla-ai/otari/pull/381) by [@tbille](https://github.com/tbille) ([`c463603`](https://github.com/mozilla-ai/otari/commit/c4636033ec0c2abb990324ad04befd0f9f159e91))
- **dashboard:** CodeRabbit follow-ups on budgets, usage, and tool tests in [#404](https://github.com/mozilla-ai/otari/pull/404) by [@njbrake](https://github.com/njbrake) ([`6a8a165`](https://github.com/mozilla-ai/otari/commit/6a8a165c1f3356e9c98cfe416089a8a6a19b10c7))
- **compose:** Bind quickstart postgres to localhost in [#413](https://github.com/mozilla-ai/otari/pull/413) by [@pcornelissen](https://github.com/pcornelissen) ([`a5e8058`](https://github.com/mozilla-ai/otari/commit/a5e80585736788ff89e54add5cccf3185ce8cc73))
- **dashboard:** Stop table selection clicks from re-rendering every row in [#416](https://github.com/mozilla-ai/otari/pull/416) by [@njbrake](https://github.com/njbrake) ([`39428aa`](https://github.com/mozilla-ai/otari/commit/39428aa8bcdc5ae94591702cdf89d7786f7dda30))
- **dashboard:** Reopen the request detail inline under the clicked activity row in [#417](https://github.com/mozilla-ai/otari/pull/417) by [@njbrake](https://github.com/njbrake) ([`4685d03`](https://github.com/mozilla-ai/otari/commit/4685d03698778dac832b9081474717fbaeec2a80))
- **dashboard:** Wrap usage stat tiles into a responsive grid on mobile in [#418](https://github.com/mozilla-ai/otari/pull/418) by [@njbrake](https://github.com/njbrake) ([`50b0cdd`](https://github.com/mozilla-ai/otari/commit/50b0cdd4cb318325aae62bcc3164cdbc70ef7eac))


### Features

- **dashboard:** Code-split route bundles in [#373](https://github.com/mozilla-ai/otari/pull/373) by [@njbrake](https://github.com/njbrake) ([`b04d3cd`](https://github.com/mozilla-ai/otari/commit/b04d3cdce0c66eed34e39a9efdb0a44b1850e1c0))
- **pricing:** Add reviewable price refresh in [#367](https://github.com/mozilla-ai/otari/pull/367) by [@njbrake](https://github.com/njbrake) ([`e5bdbb8`](https://github.com/mozilla-ai/otari/commit/e5bdbb80c595f5765b69f26f93dba751f0df0b9b))
- **pricing:** Meter cache writes and long context in [#379](https://github.com/mozilla-ai/otari/pull/379) by [@njbrake](https://github.com/njbrake) ([`7559257`](https://github.com/mozilla-ai/otari/commit/755925776ef03c3818668bca274ca4341b40ca33))
- **files:** Stream uploads and downloads instead of buffering in memory in [#380](https://github.com/mozilla-ai/otari/pull/380) by [@champ18ion](https://github.com/champ18ion) ([`cbee20e`](https://github.com/mozilla-ai/otari/commit/cbee20ebbd2db5bd5cb8d6cfc3af5927d6355cf6))
- **dashboard:** Adopt recharts and retire hand-rolled UsageChart in [#386](https://github.com/mozilla-ai/otari/pull/386) by [@njbrake](https://github.com/njbrake) ([`de90d8a`](https://github.com/mozilla-ai/otari/commit/de90d8a21c022922bbe6a9159ccdb319b2e9bddd))
- **dashboard:** Disable adding providers when OTARI_SECRET_KEY is unset in [#391](https://github.com/mozilla-ai/otari/pull/391) by [@njbrake](https://github.com/njbrake) ([`661aafc`](https://github.com/mozilla-ai/otari/commit/661aafc8c79a6aad9b6cc627e28471170782e385))
- **usage:** Ingest external usage events for API-equivalent cost tracking in [#392](https://github.com/mozilla-ai/otari/pull/392) by [@njbrake](https://github.com/njbrake) ([`bf90e94`](https://github.com/mozilla-ai/otari/commit/bf90e94a1c09cf6acbeee242a116c5666a6c8a48))
- **dashboard:** Shared table framework with filtering, pagination, selection, and bulk actions in [#415](https://github.com/mozilla-ai/otari/pull/415) by [@njbrake](https://github.com/njbrake) ([`c8e09b3`](https://github.com/mozilla-ai/otari/commit/c8e09b3b9a3b66e2ce86a9cc6a9109ed61034e53))


### Other

- Update README to remove GitHub repository link in [#394](https://github.com/mozilla-ai/otari/pull/394) by [@njbrake](https://github.com/njbrake) ([`ac51544`](https://github.com/mozilla-ai/otari/commit/ac5154469f731bfd2d10711b68ed2fdc6b094c57))



### New Contributors

- [@pcornelissen](https://github.com/pcornelissen) made their first contribution in [#413](https://github.com/mozilla-ai/otari/pull/413)
- [@champ18ion](https://github.com/champ18ion) made their first contribution in [#380](https://github.com/mozilla-ai/otari/pull/380)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.3.0...v0.4.0
## [0.3.0](https://github.com/mozilla-ai/otari/releases/tag/v0.3.0) - 2026-07-22



### Bug Fixes

- **openapi:** Add ApiKeyAuth security scheme to schema definition in [#248](https://github.com/mozilla-ai/otari/pull/248) by [@Sourav-Tripathy](https://github.com/Sourav-Tripathy) ([`ca5608c`](https://github.com/mozilla-ai/otari/commit/ca5608cbf819b147a0050c342d9f9f33ad5d0839))
- Fixing the render deploy url in [#257](https://github.com/mozilla-ai/otari/pull/257) by [@ojusave](https://github.com/ojusave) ([`d7fd902`](https://github.com/mozilla-ai/otari/commit/d7fd902623e90ba64c567a89a0db5927749e1339))
- **sandbox:** Give exec POST its own timeout above the execution budget in [#279](https://github.com/mozilla-ai/otari/pull/279) by [@njbrake](https://github.com/njbrake) ([`d7ed152`](https://github.com/mozilla-ai/otari/commit/d7ed152eb8f98c90c5478bfb8ff5d1310c087f27))
- **cli:** Honor --log-level names and reject unsupported --workers in [#284](https://github.com/mozilla-ai/otari/pull/284) by [@njbrake](https://github.com/njbrake) ([`36893fc`](https://github.com/mozilla-ai/otari/commit/36893fca684a2deb12ed75e85289e8c4da3e7b6d))
- **metrics:** Label requests by route template, not raw path in [#274](https://github.com/mozilla-ai/otari/pull/274) by [@njbrake](https://github.com/njbrake) ([`a147e42`](https://github.com/mozilla-ai/otari/commit/a147e426aa4ff12ae6636e47d479f5a08af0089a))
- **config:** Honor explicit OTARI_MODE instead of deriving from token alone in [#276](https://github.com/mozilla-ai/otari/pull/276) by [@njbrake](https://github.com/njbrake) ([`2314b23`](https://github.com/mozilla-ai/otari/commit/2314b23012f44b341f8dd5ef7bbb4079a6041bc2))
- **batches:** Enforce user resolution, budget, rate limiting, and batch ownership in [#273](https://github.com/mozilla-ai/otari/pull/273) by [@njbrake](https://github.com/njbrake) ([`3f2c23e`](https://github.com/mozilla-ai/otari/commit/3f2c23efe250de8e1c0b3c03da56e733f8d03a25))
- **usage:** Bill vision side-call before top-up and track usage report tasks in [#277](https://github.com/mozilla-ai/otari/pull/277) by [@njbrake](https://github.com/njbrake) ([`81b0677`](https://github.com/mozilla-ai/otari/commit/81b06774d27aab25107ced9de6f0cf15f3cee4c2))
- **api:** Unify error handling and hybrid streaming fallback across completion routes in [#281](https://github.com/mozilla-ai/otari/pull/281) by [@njbrake](https://github.com/njbrake) ([`ff6acb1`](https://github.com/mozilla-ai/otari/commit/ff6acb1486aa1a2f68a081fa1fd34bbb8aa8d1a5))
- **deps:** Bump any-llm to 1.21.0 to meter streaming /v1/messages usage in [#292](https://github.com/mozilla-ai/otari/pull/292) by [@njbrake](https://github.com/njbrake) ([`01335b2`](https://github.com/mozilla-ai/otari/commit/01335b29c43cad5acdea7375c5564e38d633db29))
- Return 400 for unresolvable model selectors in [#254](https://github.com/mozilla-ai/otari/pull/254) by [@AloysJehwin](https://github.com/AloysJehwin) ([`b07a37c`](https://github.com/mozilla-ai/otari/commit/b07a37c8b9208b409b4b3a9411c4f96812024fb7))
- **config:** Reject invalid OTARI_SECRET_KEY at startup in [#325](https://github.com/mozilla-ai/otari/pull/325) by [@njbrake](https://github.com/njbrake) ([`e2a8cbb`](https://github.com/mozilla-ai/otari/commit/e2a8cbb687060e82bbe443a1dbc48aa724a637ff))
- **observability:** Don't count locked-in tool-loop failures as abandoned in [#326](https://github.com/mozilla-ai/otari/pull/326) by [@njbrake](https://github.com/njbrake) ([`48e3e1d`](https://github.com/mozilla-ai/otari/commit/48e3e1df9132793564c89315bda3fda608b6ea6e))
- **auth:** Accept a raw token on the Otari-Key header, not just Bearer in [#323](https://github.com/mozilla-ai/otari/pull/323) by [@njbrake](https://github.com/njbrake) ([`794eeef`](https://github.com/mozilla-ai/otari/commit/794eeef14bc5e5f6bcc90a4f0dd9e03ed4e220fa))
- **models:** Bound provider discovery, cache failures, single-flight in [#342](https://github.com/mozilla-ai/otari/pull/342) by [@njbrake](https://github.com/njbrake) ([`7c5c79c`](https://github.com/mozilla-ai/otari/commit/7c5c79ca4164368a887c8fc8c8f48d4dca5b4165))
- **providers:** Make API key optional when the provider env var is set in [#344](https://github.com/mozilla-ai/otari/pull/344) by [@njbrake](https://github.com/njbrake) ([`f7b96c5`](https://github.com/mozilla-ai/otari/commit/f7b96c5358f3e4430c5b2796ec9af9f37d0f6b8f))
- Preserve Codex Responses metadata for OpenAI in [#364](https://github.com/mozilla-ai/otari/pull/364) by [@njbrake](https://github.com/njbrake) ([`7915544`](https://github.com/mozilla-ai/otari/commit/7915544602572b4b0b8a9ebf3b1bacc5fbe2f089))
- **dashboard:** Limit automatic provider health checks in [#363](https://github.com/mozilla-ai/otari/pull/363) by [@njbrake](https://github.com/njbrake) ([`e114665`](https://github.com/mozilla-ai/otari/commit/e114665c2988b1d2fffc8bc9ae620ab9f51b5ef1))
- Require any-llm 1.22.1 in [#369](https://github.com/mozilla-ai/otari/pull/369) by [@njbrake](https://github.com/njbrake) ([`3711f4c`](https://github.com/mozilla-ai/otari/commit/3711f4c45e01291e9f6de8eacd221e2e5f09f91d))
- **dashboard:** Streamline first-run navigation in [#368](https://github.com/mozilla-ai/otari/pull/368) by [@njbrake](https://github.com/njbrake) ([`f421a93`](https://github.com/mozilla-ai/otari/commit/f421a9328be333ec06f6b8c8a39252a52b79c6e5))


### Features

- Enforce "PERF" ruff rules by [@MooseTheRebel](https://github.com/MooseTheRebel) ([`6547fe8`](https://github.com/mozilla-ai/otari/commit/6547fe89f7b1647e4acfc7fe1d4b605725045365))
- Enforce ruff PERF rules across codebase in [#245](https://github.com/mozilla-ai/otari/pull/245) by [@MooseTheRebel](https://github.com/MooseTheRebel) ([`dd8b71d`](https://github.com/mozilla-ai/otari/commit/dd8b71d4d55129f56a73a2161c72b38c6ed939fd))
- **models:** Config-level model aliases that map to real selectors in [#229](https://github.com/mozilla-ai/otari/pull/229) by [@njbrake](https://github.com/njbrake) ([`ed1a531`](https://github.com/mozilla-ai/otari/commit/ed1a531454bd109af0fe3793bd6e1a3049ae415b))
- Add API key rotation endpoint in [#285](https://github.com/mozilla-ai/otari/pull/285) by [@njbrake](https://github.com/njbrake) ([`2756f08`](https://github.com/mozilla-ai/otari/commit/2756f0807ea2ec3654043f9d5711d83ea564dbab))
- **config:** Surface hidden otari_env settings on GatewayConfig and fix config docs in [#280](https://github.com/mozilla-ai/otari/pull/280) by [@njbrake](https://github.com/njbrake) ([`34f7a20`](https://github.com/mozilla-ai/otari/commit/34f7a20cc2b7c3fcac770a2192a431987f45e656))
- Otel tool spans telemetry in [#289](https://github.com/mozilla-ai/otari/pull/289) by [@Sourav-Tripathy](https://github.com/Sourav-Tripathy) ([`74b0d58`](https://github.com/mozilla-ai/otari/commit/74b0d5849777954b9f2fd7fb231788f86097d458))
- **ui:** Add a standalone admin dashboard for models, pricing, and settings in [#227](https://github.com/mozilla-ai/otari/pull/227) by [@njbrake](https://github.com/njbrake) ([`fc02390`](https://github.com/mozilla-ai/otari/commit/fc02390f147dda3ad0cc175740b26b5b7bef3130))
- Add agent skills and scoped review instructions in [#296](https://github.com/mozilla-ai/otari/pull/296) by [@njbrake](https://github.com/njbrake) ([`0c3542b`](https://github.com/mozilla-ai/otari/commit/0c3542bab49318e827a337d895b52de667a9106c))
- **ui:** Manage providers, pricing, and aliases at runtime from the dashboard in [#297](https://github.com/mozilla-ai/otari/pull/297) by [@njbrake](https://github.com/njbrake) ([`7d09276`](https://github.com/mozilla-ai/otari/commit/7d09276ff357a81c15f8e2643eab266808e65a74))
- **auth:** Accept x-api-key header so Anthropic-native clients work (fixes #253) in [#315](https://github.com/mozilla-ai/otari/pull/315) by [@AloysJehwin](https://github.com/AloysJehwin) ([`4b4bd96`](https://github.com/mozilla-ai/otari/commit/4b4bd96691586ba6a1c2af9f44fe179d30412281))
- **dashboard:** API key management and per-key model access control in [#318](https://github.com/mozilla-ai/otari/pull/318) by [@njbrake](https://github.com/njbrake) ([`f49d70f`](https://github.com/mozilla-ai/otari/commit/f49d70f82cb100e7d4f368998512cf8e7b7cd287))
- **observability:** Count upstream attempts abandoned before first chunk in [#324](https://github.com/mozilla-ai/otari/pull/324) by [@njbrake](https://github.com/njbrake) ([`b65e669`](https://github.com/mozilla-ai/otari/commit/b65e6690158db1a14454c51aa085175cef3273c2))
- **dashboard:** Budget and user management with two-layer model access in [#322](https://github.com/mozilla-ai/otari/pull/322) by [@njbrake](https://github.com/njbrake) ([`eac679e`](https://github.com/mozilla-ai/otari/commit/eac679e81f6e610b94730f65a05ac5de8c1021d5))
- **BREAKING:** Remove gateway/GATEWAY_ and pre-rename legacy aliases in [#314](https://github.com/mozilla-ai/otari/pull/314) by [@njbrake](https://github.com/njbrake) ([`cb89cd2`](https://github.com/mozilla-ai/otari/commit/cb89cd235f45627872841d67eb7de9d8e5275d76))
- **dashboard:** Activity / request log viewer with per-request latency in [#330](https://github.com/mozilla-ai/otari/pull/330) by [@njbrake](https://github.com/njbrake) ([`631a006`](https://github.com/mozilla-ai/otari/commit/631a006e2bc29fc85dd362271aee4f968eda59bb))
- **batches:** Add a batches table for idempotent accounting, spend folding, and strict ownership in [#340](https://github.com/mozilla-ai/otari/pull/340) by [@njbrake](https://github.com/njbrake) ([`de23b87`](https://github.com/mozilla-ai/otari/commit/de23b87ede08e71e1f91303277707e97c3b75327))
- **dashboard:** Connection toast, resizable columns, and form polish in [#343](https://github.com/mozilla-ai/otari/pull/343) by [@njbrake](https://github.com/njbrake) ([`e2ff7c8`](https://github.com/mozilla-ai/otari/commit/e2ff7c89e7e4bdf3b6392cf7bcf924fde33e5508))
- **dashboard:** Provider health monitor on the Providers page in [#347](https://github.com/mozilla-ai/otari/pull/347) by [@njbrake](https://github.com/njbrake) ([`769c713`](https://github.com/mozilla-ai/otari/commit/769c713b5c3345779175d763fd85ac4c655c9a9d))
- **dashboard:** Usage & analytics page with aggregation endpoints (#303) in [#345](https://github.com/mozilla-ai/otari/pull/345) by [@njbrake](https://github.com/njbrake) ([`2c95f65`](https://github.com/mozilla-ai/otari/commit/2c95f6522c10249aeec8fddbeb81a827be6de139))
- **dashboard:** Expand Settings with a full config viewer, wider settable set, and search in [#346](https://github.com/mozilla-ai/otari/pull/346) by [@njbrake](https://github.com/njbrake) ([`d6d8ccf`](https://github.com/mozilla-ai/otari/commit/d6d8ccff605e9ac868851a2ddf5fb445a769f93f))
- Add ability to edit alias target in dashboard in [#348](https://github.com/mozilla-ai/otari/pull/348) by [@njbrake](https://github.com/njbrake) ([`58ed119`](https://github.com/mozilla-ai/otari/commit/58ed119a870a9410ae4ef498501fdd68b8ecbcc7))
- **dashboard:** Built-in tools & guardrails configuration (#306) in [#350](https://github.com/mozilla-ai/otari/pull/350) by [@njbrake](https://github.com/njbrake) ([`35991e2`](https://github.com/mozilla-ai/otari/commit/35991e2f35876c46e11521987106895e3ff589c4))
- **dashboard:** Link provider name to filtered models page in [#352](https://github.com/mozilla-ai/otari/pull/352) by [@njbrake](https://github.com/njbrake) ([`632b68a`](https://github.com/mozilla-ai/otari/commit/632b68ad146bc0b8863a53c8aed742d33e277166))
- **dashboard:** Overview / home page (#302) in [#354](https://github.com/mozilla-ai/otari/pull/354) by [@njbrake](https://github.com/njbrake) ([`150b2b1`](https://github.com/mozilla-ai/otari/commit/150b2b1b3188155774d3e58a3ee54d691aaf9a27))
- Price cached input tokens in standalone cost calculation in [#356](https://github.com/mozilla-ai/otari/pull/356) by [@njbrake](https://github.com/njbrake) ([`1a8196e`](https://github.com/mozilla-ai/otari/commit/1a8196e44b8150c34a59fcdc863b6ce32f61d65e))
- Add dashboard key lifecycle controls in [#360](https://github.com/mozilla-ai/otari/pull/360) by [@njbrake](https://github.com/njbrake) ([`3f31c9c`](https://github.com/mozilla-ai/otari/commit/3f31c9cb6fe8f6f55a0da3dff29968da19dd0f1a))


### Other

- Add demo gif to readme in [#249](https://github.com/mozilla-ai/otari/pull/249) by [@angpt](https://github.com/angpt) ([`3566b41`](https://github.com/mozilla-ai/otari/commit/3566b410ee2078985aa1d893b5424e8f1f71af3c))


### Performance

- Async MCP/guardrail URL checks, dedupe provider resolution in [#250](https://github.com/mozilla-ai/otari/pull/250) by [@tbille](https://github.com/tbille) ([`878d12a`](https://github.com/mozilla-ai/otari/commit/878d12a1532f9277c55ca1caa0800b92370aa091))



### New Contributors

- [@Shaurya2k06](https://github.com/Shaurya2k06) made their first contribution in [#334](https://github.com/mozilla-ai/otari/pull/334)
- [@AloysJehwin](https://github.com/AloysJehwin) made their first contribution in [#315](https://github.com/mozilla-ai/otari/pull/315)
- [@Sourav-Tripathy](https://github.com/Sourav-Tripathy) made their first contribution in [#289](https://github.com/mozilla-ai/otari/pull/289)
- [@ojusave](https://github.com/ojusave) made their first contribution in [#257](https://github.com/mozilla-ai/otari/pull/257)
- [@MooseTheRebel](https://github.com/MooseTheRebel) made their first contribution in [#245](https://github.com/mozilla-ai/otari/pull/245)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.2.0...v0.3.0
## [0.2.0](https://github.com/mozilla-ai/otari/releases/tag/v0.2.0) - 2026-07-03



### Bug Fixes

- **client:** Send Postman auth as Authorization Bearer in [#220](https://github.com/mozilla-ai/otari/pull/220) by [@njbrake](https://github.com/njbrake) ([`45ba952`](https://github.com/mozilla-ai/otari/commit/45ba952422559285da7df7c0b98b6128bdc0f379))
- **ui:** Redesign root tutorial page and fix dead quickstart link in [#218](https://github.com/mozilla-ai/otari/pull/218) by [@njbrake](https://github.com/njbrake) ([`e510156`](https://github.com/mozilla-ai/otari/commit/e51015697de7d9e5d67c87d6ca8e392b53d0b667))
- **ui:** Drop "(Proxy Server)" label and add a landing-page favicon in [#222](https://github.com/mozilla-ai/otari/pull/222) by [@njbrake](https://github.com/njbrake) ([`41162c3`](https://github.com/mozilla-ai/otari/commit/41162c30c0aac47642a7968de5be7314b739f547))
- **pricing:** Warn and skip instead of crashing for unlisted providers in [#215](https://github.com/mozilla-ai/otari/pull/215) by [@njbrake](https://github.com/njbrake) ([`80c36d1`](https://github.com/mozilla-ai/otari/commit/80c36d1e92efc61825c5a8b95d1c3c91f7a7858d))


### Features

- **client:** Generate Postman collection from OpenAPI spec in [#216](https://github.com/mozilla-ai/otari/pull/216) by [@njbrake](https://github.com/njbrake) ([`07abe38`](https://github.com/mozilla-ai/otari/commit/07abe38c102a7908ae32b836a4fff12156d81f79))
- **gateway:** Classify hybrid streaming failures and envelope hybrid messages errors in [#202](https://github.com/mozilla-ai/otari/pull/202) by [@khaledosman](https://github.com/khaledosman) ([`52fc430`](https://github.com/mozilla-ai/otari/commit/52fc4300a98e1bf1ed777f45762c5d7538175ad7))
- **providers:** Support multiple named provider instances in [#219](https://github.com/mozilla-ai/otari/pull/219) by [@njbrake](https://github.com/njbrake) ([`c6576a2`](https://github.com/mozilla-ai/otari/commit/c6576a286a9de9398fbbff25741ccb19c63ac7f9))
- **sandbox:** Consume the platform code-execution resolve by [@agpituk](https://github.com/agpituk) ([`d768976`](https://github.com/mozilla-ai/otari/commit/d768976c2b040e4f74323052618948ad4811ec01))
- **hybrid:** Forward request session_label to platform usage report in [#233](https://github.com/mozilla-ai/otari/pull/233) by [@khaledosman](https://github.com/khaledosman) ([`5fdbe75`](https://github.com/mozilla-ai/otari/commit/5fdbe751e54b95cc5cafc60d332cf3dd72bc4c48))
- Opt-in first-chunk grace for the final streaming attempt in [#240](https://github.com/mozilla-ai/otari/pull/240) by [@peteski22](https://github.com/peteski22) ([`73c8837`](https://github.com/mozilla-ai/otari/commit/73c8837c3222cd14c4e6141c7d75cef659bea0e4))


### Other

- Fixed example config file in [#236](https://github.com/mozilla-ai/otari/pull/236) by [@aittalam](https://github.com/aittalam) ([`0f50350`](https://github.com/mozilla-ai/otari/commit/0f5035012966631e14e57c520c42e1518f510b26))



### New Contributors

- [@aittalam](https://github.com/aittalam) made their first contribution in [#236](https://github.com/mozilla-ai/otari/pull/236)

**Full Changelog**: https://github.com/mozilla-ai/otari/compare/v0.1.0...v0.2.0
## [0.1.0](https://github.com/mozilla-ai/otari/releases/tag/v0.1.0) - 2026-06-25



### Bug Fixes

- Add root path bootstrap for migrated test suite by [@tbille](https://github.com/tbille) ([`742ee21`](https://github.com/mozilla-ai/otari/commit/742ee210eae9b4af68a25714aacda19633002bf1))
- Fix preserve existing Vary header values in [#10](https://github.com/mozilla-ai/otari/pull/10) by [@tbille](https://github.com/tbille) ([`c9700dd`](https://github.com/mozilla-ai/otari/commit/c9700ddbe58682458e217cdf9d8099d8064c1686))
- Satisfy lint in platform mode tests and config by [@tbille](https://github.com/tbille) ([`49c2fbb`](https://github.com/mozilla-ai/otari/commit/49c2fbb1231c5b69351b6134afa8f825061a5977))
- Default to platform mode when token is set by [@tbille](https://github.com/tbille) ([`3aea381`](https://github.com/mozilla-ai/otari/commit/3aea38136eab0c1e9237899a51894ccfa5200cae))
- Resolve mypy type errors and regenerate OpenAPI spec by [@tbille](https://github.com/tbille) ([`85469ad`](https://github.com/mozilla-ai/otari/commit/85469add5e966a03e53a4224a8d24e02d7bce83a))
- **chat:** Map stream-creation errors to 502 + narrow route for mypy by [@agpituk](https://github.com/agpituk) ([`b7078ec`](https://github.com/mozilla-ai/otari/commit/b7078ecbca551f3604183dfa0f78aa93c3da646b))
- **streaming:** Bake X-Otari-Request-ID into StreamingResponse headers by [@agpituk](https://github.com/agpituk) ([`100a1d3`](https://github.com/mozilla-ai/otari/commit/100a1d36c84485221944bd0c0f9dc10cde65db46))
- **api:** Normalise naive datetimes from SQLite before tz-aware comparison by [@agpituk](https://github.com/agpituk) ([`8705c11`](https://github.com/mozilla-ai/otari/commit/8705c1127fea5e96b0b67944d5a1388b86f05d59))
- **chat:** Duck-type tool_call detection in MCP loop by [@agpituk](https://github.com/agpituk) ([`bdab428`](https://github.com/mozilla-ai/otari/commit/bdab428b83591eef742839f878f8882eb6240187))
- Address Copilot review feedback on PR #63 by [@agpituk](https://github.com/agpituk) ([`6145a7a`](https://github.com/mozilla-ai/otari/commit/6145a7a056e63f716d7b13a8ff10610ecc3dca56))
- Use requested n as fallback for image count in cost calculation by [@tbille](https://github.com/tbille) ([`cf09b00`](https://github.com/mozilla-ai/otari/commit/cf09b0084999162ec201d51f03ce0ea5ceff0e7d))
- Address Copilot review feedback on audio endpoints by [@tbille](https://github.com/tbille) ([`ba98380`](https://github.com/mozilla-ai/otari/commit/ba983802461de2355c3ae0600bd6f738df58ab0a))
- Address Copilot review feedback on PR #65 by [@agpituk](https://github.com/agpituk) ([`8855127`](https://github.com/mozilla-ai/otari/commit/88551271ffb52b11bda80710949ab34ca2f16c5d))
- **demo:** Auto-start a llamafile via $LLAMAFILE_BIN, no home-dir guessing by [@agpituk](https://github.com/agpituk) ([`bb6a6a1`](https://github.com/mozilla-ai/otari/commit/bb6a6a172185829d8aa075b4fe4d629ccc2ca087))
- **demo:** Handle empty model id from /v1/models and fix HF recipe URL by [@agpituk](https://github.com/agpituk) ([`af8af69`](https://github.com/mozilla-ai/otari/commit/af8af69f8866182b80a4d1bd07d9f23134e5f44e))
- **chat,sandbox:** Address tbille review on PR #65 by [@agpituk](https://github.com/agpituk) ([`1a001c8`](https://github.com/mozilla-ai/otari/commit/1a001c838d49b47005261bb8f8d84fe18ba75b97))
- **deps:** Use git source for any-llm-sdk instead of local path by [@tbille](https://github.com/tbille) ([`ba848ba`](https://github.com/mozilla-ai/otari/commit/ba848ba0a1d2c90c9c587d97642f9a014e101797))
- Import BatchRequestCounts from canonical module to satisfy mypy attr-defined check by [@tbille](https://github.com/tbille) ([`6fc7934`](https://github.com/mozilla-ai/otari/commit/6fc7934447c59032ec1919449ac754d7e2b9803a))
- Inject provider field into all batch endpoint responses by [@tbille](https://github.com/tbille) ([`d54e86f`](https://github.com/mozilla-ai/otari/commit/d54e86f8a739bd850f302a43d907bcd0d6ccb1c8))
- Revert AGENTS.md to main branch version by [@tbille](https://github.com/tbille) ([`ec0c21d`](https://github.com/mozilla-ai/otari/commit/ec0c21dc8e1585400178b80bd9a1e72ad8a58630))
- **deps:** Use any-llm-sdk from PyPI instead of git branch source by [@tbille](https://github.com/tbille) ([`fcfa511`](https://github.com/mozilla-ai/otari/commit/fcfa51198e5b0c748a18494bac47304583ea6bed))
- Address Copilot review feedback on batch endpoints by [@tbille](https://github.com/tbille) ([`8e33cc0`](https://github.com/mozilla-ai/otari/commit/8e33cc0e38334beaf4792143ea13d42983cf90e0))
- Address review feedback on PR #52 by [@tbille](https://github.com/tbille) ([`ce5d7c9`](https://github.com/mozilla-ai/otari/commit/ce5d7c9b43f833d4f7978347f842417362600156))
- **mypy:** Resolve type errors for moderation types and amoderation import by [@tbille](https://github.com/tbille) ([`ac4c01a`](https://github.com/mozilla-ai/otari/commit/ac4c01a55063975bbfac930a47a69b20ddc62706))
- Avoid name redefinition in moderation type shim by [@tbille](https://github.com/tbille) ([`f291039`](https://github.com/mozilla-ai/otari/commit/f291039b4e70f1757ce11836888267f23c90204b))
- Address Copilot review feedback on rerank endpoint by [@tbille](https://github.com/tbille) ([`6102855`](https://github.com/mozilla-ai/otari/commit/6102855a8515bed7ffa1ca84ef2ed32e88c0e28f))
- Use direct arerank import now that SDK exports it by [@tbille](https://github.com/tbille) ([`99bce51`](https://github.com/mozilla-ai/otari/commit/99bce51975286518e968d8874645899235a82e9c))
- **chat:** Align mcp-servers resolver status semantics with credentials resolver by [@agpituk](https://github.com/agpituk) ([`e047521`](https://github.com/mozilla-ai/otari/commit/e047521f1a25894c9979d796debfa1966ea06841))
- **web-search:** Address copilot review on PR #72 by [@agpituk](https://github.com/agpituk) ([`64cd537`](https://github.com/mozilla-ai/otari/commit/64cd5377795cedccba57c5a4e928193255bb513c))
- **web-search:** Silence init errors for unused searxng engines by [@agpituk](https://github.com/agpituk) ([`c20f170`](https://github.com/mozilla-ai/otari/commit/c20f170284f12114a40db09cbc9aa3625d63a663))
- Add missing type annotations for mypy strict mode by [@tbille](https://github.com/tbille) ([`040f26a`](https://github.com/mozilla-ai/otari/commit/040f26ac3d059f29f216d1e9cca05cc10a5ea580))
- Address Copilot review feedback on model discovery by [@tbille](https://github.com/tbille) ([`7af6773`](https://github.com/mozilla-ai/otari/commit/7af677344a066c16481c2e1f723d930706d81058))
- Address remaining Copilot review comments on model discovery by [@tbille](https://github.com/tbille) ([`ab2829d`](https://github.com/mozilla-ai/otari/commit/ab2829df9677e291569df986d9289b282586318d))
- **chat:** Align streaming tool-mode dispatch with tool_mode predicate by [@agpituk](https://github.com/agpituk) ([`934f471`](https://github.com/mozilla-ai/otari/commit/934f4716f3891989c1c5dfcbe567348ffb3433fe))
- **routes:** Address Copilot review on PR 1 by [@agpituk](https://github.com/agpituk) ([`615b5c3`](https://github.com/mozilla-ai/otari/commit/615b5c37c15c32fd79e04bf95e7157dee81b23de))
- **messages:** Map streaming backend-unreachable errors to 502 by [@agpituk](https://github.com/agpituk) ([`a61fda3`](https://github.com/mozilla-ai/otari/commit/a61fda33682af2b2e4978fa75da60853cf366bc1))
- **messages:** Address Copilot review on PR 2 by [@agpituk](https://github.com/agpituk) ([`c154aaf`](https://github.com/mozilla-ai/otari/commit/c154aaf4b1b153a95a27ea5603f69dca143818e2))
- **responses:** Map streaming backend-unreachable errors to 502 by [@agpituk](https://github.com/agpituk) ([`34f89a0`](https://github.com/mozilla-ai/otari/commit/34f89a04e303c5ecc46b5e16343af4217beb55e5))
- **responses:** Address Copilot review on PR 3 by [@agpituk](https://github.com/agpituk) ([`3fc34b6`](https://github.com/mozilla-ai/otari/commit/3fc34b6b612ef0d89fd5c57ed3f27c2af03a478d))
- **platform:** Address Copilot review on PR 4 by [@agpituk](https://github.com/agpituk) ([`c3ab2e0`](https://github.com/mozilla-ai/otari/commit/c3ab2e04d3820d75b18d4ae6d14004c5bc74ce27))
- **messages,responses:** Streaming provider errors → HTTP error + regen OpenAPI spec by [@agpituk](https://github.com/agpituk) ([`1e3273f`](https://github.com/mozilla-ai/otari/commit/1e3273f1949eba8161424572501231bcdcd55f9e))
- **tools:** Typecheck + address Copilot review on PR 86 by [@agpituk](https://github.com/agpituk) ([`f9442e7`](https://github.com/mozilla-ai/otari/commit/f9442e7f84cec7f6712ca41cb4ac8f382eabf85b))
- **budget:** Close cross-user IDOR, overspend race, and unmetered-usage bypasses by [@khaledosman](https://github.com/khaledosman) ([`9b0abbe`](https://github.com/mozilla-ai/otari/commit/9b0abbe5536aff9a77fde17ea3ce0741da636d30))
- **ci:** Typecheck async-generator aclose + regenerate openapi spec by [@khaledosman](https://github.com/khaledosman) ([`69fc2f9`](https://github.com/mozilla-ai/otari/commit/69fc2f9040d1d7e6e8ba3467fa2e6aa478256ac3))
- **review:** Address PR review on budget fix by [@khaledosman](https://github.com/khaledosman) ([`5e17af0`](https://github.com/mozilla-ai/otari/commit/5e17af02eedadc2f0c7c217d755ce2e948b5be94))
- **review:** Harden against negative/zero budget inputs + log estimated cost by [@khaledosman](https://github.com/khaledosman) ([`360bbfa`](https://github.com/mozilla-ai/otari/commit/360bbfa558d4847442d128f4bf11b37cf2e63ec3))
- **guardrails:** Address Copilot review by [@agpituk](https://github.com/agpituk) ([`d134663`](https://github.com/mozilla-ai/otari/commit/d134663f1a4d4c0e64528417da4f2ab01f1ffb48))
- **demo:** Repair guardrails demo_flow /validate formatter by [@agpituk](https://github.com/agpituk) ([`c2d7dc9`](https://github.com/mozilla-ai/otari/commit/c2d7dc9c66cd43079f2395d1e4876d0568dfe621))
- **messages:** Address review on count_tokens endpoint by [@khaledosman](https://github.com/khaledosman) ([`691ac52`](https://github.com/mozilla-ai/otari/commit/691ac526fbcaafea7445c97fa6868f7d5a607280))
- **bootstrap:** Keep bootstrap API key on a single log line in [#131](https://github.com/mozilla-ai/otari/pull/131) by [@njbrake](https://github.com/njbrake) ([`dcf2b00`](https://github.com/mozilla-ai/otari/commit/dcf2b00287b2a084d59077c5f582e5ba5e944fe6))
- **budget:** Refund the reservation on streaming pre-commit provider errors in [#129](https://github.com/mozilla-ai/otari/pull/129) by [@njbrake](https://github.com/njbrake) ([`b0ee34e`](https://github.com/mozilla-ai/otari/commit/b0ee34ee498a28f8116b7c210a25387b7a6a77ce))
- **deploy:** Dispatch to renamed otari-ai platform repo in [#141](https://github.com/mozilla-ai/otari/pull/141) by [@njbrake](https://github.com/njbrake) ([`8823fea`](https://github.com/mozilla-ai/otari/commit/8823feaa60ebd7f6ac06caab11e602716f19b682))
- **sdk-codegen:** Type response schemas in serialization mode so reasoning is a string in [#145](https://github.com/mozilla-ai/otari/pull/145) by [@njbrake](https://github.com/njbrake) ([`55d80f2`](https://github.com/mozilla-ai/otari/commit/55d80f2cdb736e5bd2a9db1867e40e1882ca53a6))
- **files:** Bill vision side-calls, harden delete + retention docs by [@khaledosman](https://github.com/khaledosman) ([`d849cfe`](https://github.com/mozilla-ai/otari/commit/d849cfe8dd380c9360992855d909214f5c7073af))
- **files:** Address review (bare-string Responses input, vision token cap, epoch skew) by [@khaledosman](https://github.com/khaledosman) ([`34e642f`](https://github.com/mozilla-ai/otari/commit/34e642fcaf2962d51008308a55f52052e636ffa0))
- **docker:** Keep python 3.14, bump onnxruntime instead of downgrading in [#159](https://github.com/mozilla-ai/otari/pull/159) by [@njbrake](https://github.com/njbrake) ([`a83442a`](https://github.com/mozilla-ai/otari/commit/a83442ab0c16d0a3c2e341e2b6700d656ee05446))
- **codegen:** Name free-form-object union arrays so Go generates valid syntax in [#166](https://github.com/mozilla-ai/otari/pull/166) by [@njbrake](https://github.com/njbrake) ([`ea973fe`](https://github.com/mozilla-ai/otari/commit/ea973feec324ae944f98258940debf1abea8931d))
- **codegen:** Map bare empty-schema union members to FreeFormObject in [#180](https://github.com/mozilla-ai/otari/pull/180) by [@njbrake](https://github.com/njbrake) ([`69af27e`](https://github.com/mozilla-ai/otari/commit/69af27ecce4e3a0b87369e35752ad7bfb4c7152a))
- **usage:** Treat 402 from the usage-report endpoint as non-retryable by [@khaledosman](https://github.com/khaledosman) ([`3f9c767`](https://github.com/mozilla-ai/otari/commit/3f9c767889d8c1735ee6e37df0631b0c4eea4346))
- **fallback:** Treat 404/405/409/410 as retryable so model-unavailable falls through by [@agpituk](https://github.com/agpituk) ([`670165d`](https://github.com/mozilla-ai/otari/commit/670165d6bc785d171ca4886f125d774c732ff49d))
- **fallback:** Report each failed attempt when the whole chain is exhausted by [@agpituk](https://github.com/agpituk) ([`039ce8c`](https://github.com/mozilla-ai/otari/commit/039ce8c7e15bfc09209c13b1d6482382a1c24a28))
- **fallback:** Log dropped inline usage-report failures; drop em dashes in [#174](https://github.com/mozilla-ai/otari/pull/174) by [@khaledosman](https://github.com/khaledosman) ([`14610be`](https://github.com/mozilla-ai/otari/commit/14610be4a1e985524fb47fd3310ee268ac8f6b6a))
- **fallback:** Report each failed attempt when a streaming chain is exhausted by [@agpituk](https://github.com/agpituk) ([`98be421`](https://github.com/mozilla-ai/otari/commit/98be42158e93ec8531e92c5e0fa72a6a6d4372c2))
- **fallback:** Don't block cancellation or leak the backend stack on all-failed stream in [#176](https://github.com/mozilla-ai/otari/pull/176) by [@khaledosman](https://github.com/khaledosman) ([`ed0978b`](https://github.com/mozilla-ai/otari/commit/ed0978bd3a04f8ee33773a1d400b6a8c1587b7e9))
- **fallback:** Bound the inline usage-report flush; dedupe all-failed test by [@khaledosman](https://github.com/khaledosman) ([`419e19b`](https://github.com/mozilla-ai/otari/commit/419e19b8da444c5c87c5e0cd17b64977ca416d54))


### Features

- Extract gateway runtime into standalone service repo by [@tbille](https://github.com/tbille) ([`522fe09`](https://github.com/mozilla-ai/otari/commit/522fe09d2fa7f3c4860d8e1a90a9854d3a31aa3f))
- Add platform mode startup gating and API surface by [@tbille](https://github.com/tbille) ([`68e9538`](https://github.com/mozilla-ai/otari/commit/68e953884699166f7b2a5074ecfb522ee6c0b0e2))
- Integrate platform resolve and async usage reporting by [@tbille](https://github.com/tbille) ([`c491bba`](https://github.com/mozilla-ai/otari/commit/c491bba152d48fb92555f85e550a3e66c90e5b20))
- **gateway:** Add enable_docs config to disable FastAPI docs endpoints by [@tbille](https://github.com/tbille) ([`786dc75`](https://github.com/mozilla-ai/otari/commit/786dc75266aa123e9a2a90e466188cb63190232a))
- **asyncio:** Convert DB layer to async, add budget strategies and log writer by [@tbille](https://github.com/tbille) ([`3e593b6`](https://github.com/mozilla-ai/otari/commit/3e593b664154224d60fbf128d0c448892aebf94f))
- **pricing:** Add effective_at to model_pricing for historical price tracking by [@tbille](https://github.com/tbille) ([`e1d69b9`](https://github.com/mozilla-ai/otari/commit/e1d69b9de3ece62ec7398fde8eefdb808658bc40))
- **gateway:** Add GET /v1/usage bulk endpoint with time range filters by [@tbille](https://github.com/tbille) ([`139fef9`](https://github.com/mozilla-ai/otari/commit/139fef95ec734d63f47928b293cefcaf569ab525))
- Add POST /v1/responses endpoint for OpenAI Responses API by [@tbille](https://github.com/tbille) ([`b9b0e59`](https://github.com/mozilla-ai/otari/commit/b9b0e59228ffd9fec8db013753c19a59f9101cbf))
- **gateway:** Rename API_KEY_HEADER from X-AnyLLM-Key to AnyLLM-Key by [@peteski22](https://github.com/peteski22) ([`a006df8`](https://github.com/mozilla-ai/otari/commit/a006df8096a072ddd1ff66a1edfa9a6c3dab069e))
- **gateway:** Accept legacy X-AnyLLM-Key header for back-compat by [@tbille](https://github.com/tbille) ([`a6f00e6`](https://github.com/mozilla-ai/otari/commit/a6f00e6d26153c476b4f5966a40128a16884183f))
- **chat:** Walk multi-attempt resolve responses with retry on transient errors by [@agpituk](https://github.com/agpituk) ([`08e4370`](https://github.com/mozilla-ai/otari/commit/08e4370ab2160318b2b599e6e0ca612795823505))
- **streaming:** First-chunk gate for routing-policy fallback (v1.1) by [@agpituk](https://github.com/agpituk) ([`24e39fe`](https://github.com/mozilla-ai/otari/commit/24e39fe307d5223c8f253058e990fa62ea710b57))
- **chat:** MCP tool-use loop with streaming support by [@agpituk](https://github.com/agpituk) ([`850be4c`](https://github.com/mozilla-ai/otari/commit/850be4ce9da76fe240ab5414db2b986a4045ef42))
- **chat:** URL safety, content-block rendering, hardened error handling by [@agpituk](https://github.com/agpituk) ([`5724cba`](https://github.com/mozilla-ai/otari/commit/5724cbad9c4cc69c893370d9fdd979802a8ab146))
- Add POST /v1/images/generations endpoint by [@tbille](https://github.com/tbille) ([`f99061b`](https://github.com/mozilla-ai/otari/commit/f99061b16b7b2485f1a93e4404c606596c3947bd))
- Add POST /v1/audio/transcriptions and /v1/audio/speech endpoints by [@tbille](https://github.com/tbille) ([`6749d47`](https://github.com/mozilla-ai/otari/commit/6749d474d12714e82f9e71f6a665e27cf99412f2))
- **chat:** Code execution via sandbox container with multi-keyword detection by [@agpituk](https://github.com/agpituk) ([`0df1f89`](https://github.com/mozilla-ai/otari/commit/0df1f891d36c0d480251f4cecd7ea8d3ecb2f2b2))
- **chat:** Resolve workspace-scoped MCP server ids in platform mode by [@agpituk](https://github.com/agpituk) ([`fe8bbf1`](https://github.com/mozilla-ai/otari/commit/fe8bbf14a6b0ec3873a4e45c15d0a68e2fe2849b))
- **chat:** Hoist user_token + narrow type guard for platform resolve by [@agpituk](https://github.com/agpituk) ([`3cfbf8a`](https://github.com/mozilla-ai/otari/commit/3cfbf8aabe40a7049fc68a42ec4589ed11676283))
- **chat:** Web_search tool via SearXNG-compatible backend with content extraction by [@agpituk](https://github.com/agpituk) ([`07c14c0`](https://github.com/mozilla-ai/otari/commit/07c14c0e09b76294479a2f4a4c9d1f5fb076efb1))
- Auto-discover models from configured providers for /v1/models by [@tbille](https://github.com/tbille) ([`0c95f3b`](https://github.com/mozilla-ai/otari/commit/0c95f3bc65cf2aac16f365e6196164a8cf8fabb8))
- **chat:** Pre-lock-in fallback for tool-loop requests by [@agpituk](https://github.com/agpituk) ([`b4866ce`](https://github.com/mozilla-ai/otari/commit/b4866ce413fc4b4f8b2140e4be719422dadc6389))
- **messages:** MCP / sandbox / web_search on /v1/messages by [@agpituk](https://github.com/agpituk) ([`1fa3e47`](https://github.com/mozilla-ai/otari/commit/1fa3e47e8ab536b2b87233d5e5faf266d8b8cdef))
- **messages:** Wire on_first_response into anthropic_tool_loop by [@agpituk](https://github.com/agpituk) ([`65ce24a`](https://github.com/mozilla-ai/otari/commit/65ce24a2619063e4667a8c2ccdba19b204a13ffe))
- **responses:** MCP / sandbox / web_search on /v1/responses by [@agpituk](https://github.com/agpituk) ([`92b9aa1`](https://github.com/mozilla-ai/otari/commit/92b9aa12616b08e55032b84bb010ce27b2fde481))
- **responses:** Wire on_first_response into responses_tool_loop by [@agpituk](https://github.com/agpituk) ([`a8bfe78`](https://github.com/mozilla-ai/otari/commit/a8bfe7847dee5b24530905969d1d09c12b2b0379))
- **platform:** Platform-mode routing for /v1/messages and /v1/responses by [@agpituk](https://github.com/agpituk) ([`4cc54f8`](https://github.com/mozilla-ai/otari/commit/4cc54f80b2a58176f3a5fcd65215f7393696df58))
- **BREAKING:** **tools:** Explicit otari_* gateway tool shapes (BREAKING) by [@agpituk](https://github.com/agpituk) ([`259a267`](https://github.com/mozilla-ai/otari/commit/259a267eb11eebdb49d90a32f8fb2ec8fd248fb1))
- **demo:** --brave flag for the web-search demo by [@agpituk](https://github.com/agpituk) ([`b67b413`](https://github.com/mozilla-ai/otari/commit/b67b4136217b8a3f44d34a17d08a21568a1b5096))
- **guardrails:** Request-level guardrails across all endpoints by [@agpituk](https://github.com/agpituk) ([`41bb2a9`](https://github.com/mozilla-ai/otari/commit/41bb2a9558d77c9df608e587cba94bed7aa1a1af))
- **guardrails:** Default to PIGuard via encoderfile, monitor mode by [@agpituk](https://github.com/agpituk) ([`16632cd`](https://github.com/mozilla-ai/otari/commit/16632cd054ec5aee86e98009c1ff7343e32d5f16))
- Add CodeRabbit configuration in [#110](https://github.com/mozilla-ai/otari/pull/110) by [@njbrake](https://github.com/njbrake) ([`f52cdd1`](https://github.com/mozilla-ai/otari/commit/f52cdd1616f3aeb1a197bfbb57a39d49cf5ab8aa))
- **messages:** Add /v1/messages/count_tokens for Claude Code support by [@khaledosman](https://github.com/khaledosman) ([`2664e11`](https://github.com/mozilla-ai/otari/commit/2664e11d7e27ac65613ddca744660c8320a61afe))
- Add PR template and enforcement workflow in [#123](https://github.com/mozilla-ai/otari/pull/123) by [@njbrake](https://github.com/njbrake) ([`690996c`](https://github.com/mozilla-ai/otari/commit/690996c33ac3f99a075dec6488ed88ebbb125059))
- **sdk-codegen:** Emit the rust core as an inlined src/_client module in [#136](https://github.com/mozilla-ai/otari/pull/136) by [@njbrake](https://github.com/njbrake) ([`aca95e3`](https://github.com/mozilla-ai/otari/commit/aca95e34f12971a6d493fe4f40dcca72ba78d650))
- **sdk-codegen:** Coordinate SDK releases with stamped spec version and staleness alert in [#137](https://github.com/mozilla-ai/otari/pull/137) by [@njbrake](https://github.com/njbrake) ([`3996758`](https://github.com/mozilla-ai/otari/commit/39967588208d6884f4569511237d9bd2e836df24))
- **web-search:** Per-workspace web-search policy via platform resolve in [#144](https://github.com/mozilla-ai/otari/pull/144) by [@agpituk](https://github.com/agpituk) ([`a2fc5c8`](https://github.com/mozilla-ai/otari/commit/a2fc5c8bdfe0e196dadbda8d4fd14ee3af3f6428))
- **files:** File uploads + document understanding for local models by [@khaledosman](https://github.com/khaledosman) ([`56ba31e`](https://github.com/mozilla-ai/otari/commit/56ba31e47b48d515445466ff6d7db7d7ec2f90f3))
- **api:** Derive request schemas from any-llm Params to stop param drift in [#160](https://github.com/mozilla-ai/otari/pull/160) by [@njbrake](https://github.com/njbrake) ([`d3948a1`](https://github.com/mozilla-ai/otari/commit/d3948a1ddea7140cfb9e2b040cd7b9a7be19becf))
- **web-search:** Forward X-Gateway-Token to the search backend in [#164](https://github.com/mozilla-ai/otari/pull/164) by [@agpituk](https://github.com/agpituk) ([`2ec9053`](https://github.com/mozilla-ai/otari/commit/2ec9053b5be5a8408a42b6f38a2bb5b88cfa5cdc))
- Generate the changelog and release notes from commits with git-cliff in [#162](https://github.com/mozilla-ai/otari/pull/162) by [@njbrake](https://github.com/njbrake) ([`c2d3eb2`](https://github.com/mozilla-ai/otari/commit/c2d3eb2142ec68f807834d2087961b154d1a27a3))
- **codegen:** Type the image-generation response from any-llm ImagesResponse in [#178](https://github.com/mozilla-ai/otari/pull/178) by [@njbrake](https://github.com/njbrake) ([`90f4523`](https://github.com/mozilla-ai/otari/commit/90f4523bd862af267a157a0fc944d938479ad192))
- **sandbox:** Forward caller token to the sandbox backend as Bearer auth in [#182](https://github.com/mozilla-ai/otari/pull/182) by [@agpituk](https://github.com/agpituk) ([`a74c8bf`](https://github.com/mozilla-ai/otari/commit/a74c8bfafd0d4cc9a85772c684a45befe64a209f))
- **usage:** Forward provider cached-token counts in usage reports in [#196](https://github.com/mozilla-ai/otari/pull/196) by [@tbille](https://github.com/tbille) ([`1b6a80e`](https://github.com/mozilla-ai/otari/commit/1b6a80e6803d86464b7bde64270e3e644110a95c))
- **gateway:** Classify upstream provider errors into specific safe responses in [#197](https://github.com/mozilla-ai/otari/pull/197) by [@khaledosman](https://github.com/khaledosman) ([`01df970`](https://github.com/mozilla-ai/otari/commit/01df97061d0f0a37ca8e286f000f52d4a7b4031f))
- **deploy:** Add Deploy on Railway template scaffold and button in [#210](https://github.com/mozilla-ai/otari/pull/210) by [@njbrake](https://github.com/njbrake) ([`528c9be`](https://github.com/mozilla-ai/otari/commit/528c9bebea0813d3368254ad9bc982070ac05e54))
- **config:** Support full provider/pricing config via environment in [#211](https://github.com/mozilla-ai/otari/pull/211) by [@njbrake](https://github.com/njbrake) ([`022a8dc`](https://github.com/mozilla-ai/otari/commit/022a8dced6b64ba4bd3d16d31c955626c322c8bb))
- **pricing:** Add genai-prices default pricing fallback in [#201](https://github.com/mozilla-ai/otari/pull/201) by [@njbrake](https://github.com/njbrake) ([`9880f58`](https://github.com/mozilla-ai/otari/commit/9880f582f87f04d18d361195fbfc1ea8b806f6d1))


### Other

- Standardize logger placeholders across gateway modules in [#12](https://github.com/mozilla-ai/otari/pull/12) by [@tbille](https://github.com/tbille) ([`8c92ed8`](https://github.com/mozilla-ai/otari/commit/8c92ed84387417751bdf1438fb0b5f6692c2b9fa))
- Add Ruff linting with local and CI enforcement in [#14](https://github.com/mozilla-ai/otari/pull/14) by [@tbille](https://github.com/tbille) ([`e0bd004`](https://github.com/mozilla-ai/otari/commit/e0bd0044d2217f9172972c1bcb881cc749e7280c))
- Make Vertex credential setup request-local in [#17](https://github.com/mozilla-ai/otari/pull/17) by [@tbille](https://github.com/tbille) ([`df52553`](https://github.com/mozilla-ai/otari/commit/df52553fb92aa01d5706d5780c0628da9d83a39f))
- Avoid row lock during preflight budget checks in [#18](https://github.com/mozilla-ai/otari/pull/18) by [@tbille](https://github.com/tbille) ([`1deb7e9`](https://github.com/mozilla-ai/otari/commit/1deb7e95d3c8152475deafd4f63a4eb2cdb42c8c))
- Remove unused domain exception hierarchy in [#23](https://github.com/mozilla-ai/otari/pull/23) by [@tbille](https://github.com/tbille) ([`87e30f5`](https://github.com/mozilla-ai/otari/commit/87e30f5986685371e2cf245c13e217c6657f5518))
- Drop user_id labels from rate and budget counters in [#21](https://github.com/mozilla-ai/otari/pull/21) by [@tbille](https://github.com/tbille) ([`a88a432`](https://github.com/mozilla-ai/otari/commit/a88a4324a46e730c6e014488e77e86a7c9381a32))
- Adding release actions by [@macaab26](https://github.com/macaab26) ([`eed4b97`](https://github.com/mozilla-ai/otari/commit/eed4b97946e800fdaebf084ba5f4f0ccc402ff6d))
- Changing tags naming by [@macaab26](https://github.com/macaab26) ([`59550be`](https://github.com/mozilla-ai/otari/commit/59550be0ec5ef884eb95c6abc09153b0feef3f50))
- Any-llm → otari across the project by [@tbille](https://github.com/tbille) ([`0153cc2`](https://github.com/mozilla-ai/otari/commit/0153cc22c98bf78aaa472e4633ef04176468e325))
- Docker image mzdotai/gateway → mzdotai/otari by [@tbille](https://github.com/tbille) ([`2ffd357`](https://github.com/mozilla-ai/otari/commit/2ffd3578ed42182f7ba782e00623d4a77131eb4c))
- Rename AWS ECS cluster and service to otari-ai naming convention by [@tbille](https://github.com/tbille) ([`d5ab256`](https://github.com/mozilla-ai/otari/commit/d5ab2568af5b3a506f9c6d8043cea805b5f84ae5))
- Update to readme to include Otari in title by [@tbille](https://github.com/tbille) ([`d537202`](https://github.com/mozilla-ai/otari/commit/d537202597411b7f0f7a9720ff284defd415d9c2))
- Add batch API endpoints for asynchronous LLM processing by [@tbille](https://github.com/tbille) ([`08d77e5`](https://github.com/mozilla-ai/otari/commit/08d77e5998dbb9dc9a5ab0e00c97887010d86885))
- Fix batch API review issues: add FIXME for results endpoint, usage logging, error handling, and missing tests by [@tbille](https://github.com/tbille) ([`4960a8b`](https://github.com/mozilla-ai/otari/commit/4960a8b199e0276658daffbdb87acd47f8381469))
- Move Batch import out of TYPE_CHECKING and add SDK batch result imports by [@tbille](https://github.com/tbille) ([`a042fd6`](https://github.com/mozilla-ai/otari/commit/a042fd691c794b367e1205c5237cf1756f5a2967))
- Remove dead db parameter from log_batch_usage and fix model sentinel by [@tbille](https://github.com/tbille) ([`a0b6c1d`](https://github.com/mozilla-ai/otari/commit/a0b6c1dd459c58ac3063d3777511bab1418d3419))
- Switch get_db to get_db_if_needed and add BackgroundTasks parameter by [@tbille](https://github.com/tbille) ([`b8c1159`](https://github.com/mozilla-ai/otari/commit/b8c1159ab4afe8e9e8cd24f9579316588c66e191))
- Use aretrieve_batch_results and BatchNotCompleteError in results endpoint by [@tbille](https://github.com/tbille) ([`28f6ed8`](https://github.com/mozilla-ai/otari/commit/28f6ed8ae66add8ddac9dd305d5da71d57026c58))
- Mock split_model_provider in invalid model format test by [@tbille](https://github.com/tbille) ([`f523fd4`](https://github.com/mozilla-ai/otari/commit/f523fd4f4631efa1c81d24fbff067de8a2a085e1))
- Update results endpoint tests to use aretrieve_batch_results by [@tbille](https://github.com/tbille) ([`e2912a5`](https://github.com/mozilla-ai/otari/commit/e2912a52c146b63ac0335ee27006b3fb6dc31dd2))
- Pin any-llm-sdk to local source with batch result types by [@tbille](https://github.com/tbille) ([`d70ca88`](https://github.com/mozilla-ai/otari/commit/d70ca88baa96f3131b5d7c8206f688d46447727b))
- Update AGENTS.md with batch API spec and sync uv.lock for local SDK by [@tbille](https://github.com/tbille) ([`cae8709`](https://github.com/mozilla-ai/otari/commit/cae8709044dae686a7ae7c0b6b066d4fa09a4933))
- Add moderations route mirroring /v1/embeddings by [@tbille](https://github.com/tbille) ([`85446bc`](https://github.com/mozilla-ai/otari/commit/85446bccabc349fb7b535fb23d7f9b5797626272))
- Register moderations router in standalone mode by [@tbille](https://github.com/tbille) ([`0557127`](https://github.com/mozilla-ai/otari/commit/0557127dbbb1b946b8e65e06698b89a0e7537965))
- Add integration tests for /v1/moderations endpoint by [@tbille](https://github.com/tbille) ([`e80faf3`](https://github.com/mozilla-ai/otari/commit/e80faf3a28177c65cdcff2ebfd4f14d7e5cffaa8))
- Document /v1/moderations in README API surface by [@tbille](https://github.com/tbille) ([`69c9198`](https://github.com/mozilla-ai/otari/commit/69c919814a6fa9491124844b9c5fc873e0068884))
- Add local ModerationResponse/ModerationResult types by [@tbille](https://github.com/tbille) ([`776c477`](https://github.com/mozilla-ai/otari/commit/776c477b6674cfa2ec99ed251edd72935ac2229b))
- Fix moderations route import against older any-llm-sdk by [@tbille](https://github.com/tbille) ([`317b3f1`](https://github.com/mozilla-ai/otari/commit/317b3f1278c746c82234044427cc8c21899aec25))
- Import moderation types from gateway-local module in tests by [@tbille](https://github.com/tbille) ([`db30a43`](https://github.com/mozilla-ai/otari/commit/db30a43b3e7f414a5a6ce464e46cd3cb6099a161))
- Regenerate OpenAPI spec for /v1/moderations route by [@tbille](https://github.com/tbille) ([`7a799d6`](https://github.com/mozilla-ai/otari/commit/7a799d6234002bfa026dc6a2f6b06b420e4c2e81))
- Final uncommitted changes for add-moderation-api-support by [@tbille](https://github.com/tbille) ([`7161e1f`](https://github.com/mozilla-ai/otari/commit/7161e1fa1e8865beda6a09424c45bf0999bf6d9d))
- Add POST /v1/rerank route handler and register router by [@tbille](https://github.com/tbille) ([`cdc1ea4`](https://github.com/mozilla-ai/otari/commit/cdc1ea49be78db5c130f2273b44fa6847b99fefa))
- Add integration tests for /v1/rerank endpoint by [@tbille](https://github.com/tbille) ([`a77162d`](https://github.com/mozilla-ai/otari/commit/a77162d253699c6cf18533440b4844226e84c4ef))
- Regenerate OpenAPI spec with /v1/rerank endpoint by [@tbille](https://github.com/tbille) ([`d624ccb`](https://github.com/mozilla-ai/otari/commit/d624ccbbd9f31fc745284bf76e4e6fd997e8d12b))
- Default PLATFORM_BASE_URL for otari.ai by [@tbille](https://github.com/tbille) ([`d373516`](https://github.com/mozilla-ai/otari/commit/d3735167388c03b80f37cc41e44cb492cccde7ef))
- Rename platform token env var to OTARI_AI_TOKEN by [@tbille](https://github.com/tbille) ([`bc93f37`](https://github.com/mozilla-ai/otari/commit/bc93f37b1d9bfe6d5788782921ea25aee9e1d8b9))
- Support OTARI_* env vars for core settings by [@tbille](https://github.com/tbille) ([`fdfcc35`](https://github.com/mozilla-ai/otari/commit/fdfcc359e812a976bf1308f14d2f4fa19c040192))
- Deleting deployment actions by [@macaab26](https://github.com/macaab26) ([`6519e60`](https://github.com/mozilla-ai/otari/commit/6519e60a3657a9ca10e0fa78e0de82dd3b9cfed1))
- Adding trigger for the platform by [@macaab26](https://github.com/macaab26) ([`bd29d0f`](https://github.com/mozilla-ai/otari/commit/bd29d0f13efc453f3ab7e463cbf94773d6c45386))
- Accept gw_ API key prefix by [@tbille](https://github.com/tbille) ([`5c548ef`](https://github.com/mozilla-ai/otari/commit/5c548ef1552cbcc0ada99bed51757040bb40d5b2))
- Add CLAUDE.md as a symlink to AGENTS.md in [#98](https://github.com/mozilla-ai/otari/pull/98) by [@njbrake](https://github.com/njbrake) ([`156fd4e`](https://github.com/mozilla-ai/otari/commit/156fd4eb28832e755dd5fa2343f235ef325e919c))
- Refresh README: ecosystem framing + SDK links in [#104](https://github.com/mozilla-ai/otari/pull/104) by [@njbrake](https://github.com/njbrake) ([`c46de4e`](https://github.com/mozilla-ai/otari/commit/c46de4e845e91550a8ed2d18ca7c99466a95cb65))
- SDK automatic codegen from OpenAPI spec in [#99](https://github.com/mozilla-ai/otari/pull/99) by [@njbrake](https://github.com/njbrake) ([`ac8bb58`](https://github.com/mozilla-ai/otari/commit/ac8bb58f3b1fbb0f21a274c1119d3b2cbf0a4f89))
- Pin OpenAPI Generator via openapitools.json in SDK codegen workflow in [#109](https://github.com/mozilla-ai/otari/pull/109) by [@njbrake](https://github.com/njbrake) ([`3be3d54`](https://github.com/mozilla-ai/otari/commit/3be3d542235bd812b77b9ec20a01c90cba0d2bb9))
- Tech-debt cleanup: delete dead src/ shims, ToolBackend Protocol, document narrowing asserts in [#117](https://github.com/mozilla-ai/otari/pull/117) by [@njbrake](https://github.com/njbrake) ([`d87e3fa`](https://github.com/mozilla-ai/otari/commit/d87e3fa5dabe76504e6f68bcf472f333b5fe5fbe))
- Fix intermittent auth 500s from SQLite lock contention (#106) in [#115](https://github.com/mozilla-ai/otari/pull/115) by [@njbrake](https://github.com/njbrake) ([`bde1b1f`](https://github.com/mozilla-ai/otari/commit/bde1b1f228d01a485144becb646a989b2bc58ef4))
- Docs/refactor in [#119](https://github.com/mozilla-ai/otari/pull/119) by [@angpt](https://github.com/angpt) ([`1286093`](https://github.com/mozilla-ai/otari/commit/1286093710fa4a63c27c130d9a1c1da2ef6fc7b2))
- Consolidate the chat/messages/responses request pipelines onto a shared core in [#130](https://github.com/mozilla-ai/otari/pull/130) by [@njbrake](https://github.com/njbrake) ([`172325d`](https://github.com/mozilla-ai/otari/commit/172325db39eaf90f474aa94d9b06fdc221d58a75))
- Change repository name in gateway-docker.yml by [@njbrake](https://github.com/njbrake) ([`d4b29f7`](https://github.com/mozilla-ai/otari/commit/d4b29f7a7d346bb5764e1aa927f970d51da74c4c))
- Rename "Otari Gateway" to "Otari" in [#142](https://github.com/mozilla-ai/otari/pull/142) by [@njbrake](https://github.com/njbrake) ([`8cd4f7f`](https://github.com/mozilla-ai/otari/commit/8cd4f7f91a282a81c7be8b508f6038bd55a21977))


### Performance

- Optimize rate limiter hot path with deque in [#20](https://github.com/mozilla-ai/otari/pull/20) by [@tbille](https://github.com/tbille) ([`93d3e2e`](https://github.com/mozilla-ai/otari/commit/93d3e2ec95ad4daf4b0a20c832ef213d0636e440))
- Throttle api key last_used_at commit frequency in [#19](https://github.com/mozilla-ai/otari/pull/19) by [@tbille](https://github.com/tbille) ([`02a41aa`](https://github.com/mozilla-ai/otari/commit/02a41aa3de3428f35ffca256675e7c8329f95083))


### Security

- Require auth for pricing read endpoints in [#24](https://github.com/mozilla-ai/otari/pull/24) by [@tbille](https://github.com/tbille) ([`60eeb61`](https://github.com/mozilla-ai/otari/commit/60eeb614e9d58f1d43280fb8ba74acc6f67fe2b5))



### New Contributors

- [@njbrake](https://github.com/njbrake) made their first contribution in [#214](https://github.com/mozilla-ai/otari/pull/214)
- [@khaledosman](https://github.com/khaledosman) made their first contribution in [#212](https://github.com/mozilla-ai/otari/pull/212)
- [@dependabot[bot]](https://github.com/dependabot[bot]) made their first contribution in [#193](https://github.com/mozilla-ai/otari/pull/193)
- [@tbille](https://github.com/tbille) made their first contribution in [#196](https://github.com/mozilla-ai/otari/pull/196)
- [@angpt](https://github.com/angpt) made their first contribution in [#119](https://github.com/mozilla-ai/otari/pull/119)
- [@macaab26](https://github.com/macaab26) made their first contribution in [#85](https://github.com/mozilla-ai/otari/pull/85)


