export type MemoryConfig = Record<string, any>;
export const layerNames = ['recent', 'profile', 'relevant', 'global_profile', 'bio', 'history_search'];

export const extractorEnabled = (value: any) =>
	value === true ||
	(value != null && typeof value === 'object' && (value.enabled === undefined || !!value.enabled));

export const defaultLayer = (layer: string, extractor: boolean) =>
	layer === 'bio' ? !extractor : layer !== 'global_profile';

export const memoryConfigError = (config?: MemoryConfig) => {
	const scope = config?.scope;
	if (scope && (scope === 'global' || !/^[a-z0-9][a-z0-9_-]{0,31}$/.test(scope))) {
		return 'settings.admin.models.memorySystem.scope.invalid';
	}
	const max = config?.extractor?.max_per_turn;
	if (
		extractorEnabled(config?.extractor) && max !== undefined &&
		(!Number.isInteger(max) || max < 1 || max > 10)
	) {
		return 'settings.admin.models.memorySystem.maxPerTurn.invalid';
	}
};

export function compactMemoryConfig(config?: MemoryConfig): MemoryConfig | undefined {
	const result = { ...config };
	if (!result.scope) delete result.scope;
	const enabled = extractorEnabled(result.extractor);
	const options = typeof result.extractor === 'object' ? { ...result.extractor } : {};
	delete options.enabled;
	for (const key of ['scene', 'model']) {
		if (enabled && typeof options[key] === 'string' && options[key].trim()) options[key] = options[key].trim();
		else delete options[key];
	}
	if (!enabled || options.max_per_turn == null || options.max_per_turn === 3) delete options.max_per_turn;
	if (Object.keys(options).length) result.extractor = { ...options, enabled };
	else if (enabled) result.extractor = true;
	else delete result.extractor;

	const layers = { ...result.layers };
	for (const layer of layerNames) {
		if (layers[layer] === defaultLayer(layer, enabled) || (layer === 'global_profile' && !result.scope)) {
			delete layers[layer];
		}
	}
	if (Object.keys(layers).length) result.layers = layers;
	else delete result.layers;
	return Object.keys(result).length ? result : undefined;
}
