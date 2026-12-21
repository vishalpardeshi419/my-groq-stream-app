const JAVASCRIPT_IDENTIFIERS =
  /\b(?:java\s*script|ecmascript|js|node\.?js)\b/i;
const OTHER_LANGUAGE_TERMS =
  /\b(?:python|java|c\+\+|c#|golang|rust|ruby|php|swift|kotlin)\b/i;
const JAVASCRIPT_CONCEPTS =
  /\b(?:comparison\s+operators?|strict\s+equality|loose\s+equality|type\s+coercion|arrow\s+functions?|promises?|async\s*\/\s*await|event\s+loop|hoisting|prototypes?|closures?|dom|document\s+object\s+model|template\s+liter(?:al|als)|spread\s+syntax|rest\s+parameters?|destructuring|nullish\s+coalescing|optional\s+chaining|console\.log)\b/i;

export function isJavaScriptQuestion(question: string) {
  if (JAVASCRIPT_IDENTIFIERS.test(question)) return true;
  if (OTHER_LANGUAGE_TERMS.test(question)) return false;
  return (
    JAVASCRIPT_CONCEPTS.test(question) ||
    /(?:===|!==|=>|\?\?|\?\.)/.test(question)
  );
}
